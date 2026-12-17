"""Save the video a web page plays, the way a "video downloader" browser extension does.

Some sites give no file link: the page's own player streams the video, often switching picture
quality as it goes. This module opens the page in a headless Chrome and saves it in one of two ways:

1. If the page loads a plain video file or an HLS playlist, that file is downloaded as it is.
2. Otherwise the video element is recorded while it plays (in real time, as the browser decodes it),
   and the recording is converted to MP4.

It uses only the standard library: a small WebSocket client talks to Chrome over the DevTools
protocol. Video protected by DRM plays as black in a recording, and that is detected and reported.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import random
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from . import download

log = logging.getLogger(__name__)

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
CHROME_PATHS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
)
CHROME_NAMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome")
CHUNK = 700_000  # bytes per message from the page to this program (before base64)
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


class CaptureError(Exception):
    """Raised when a page's video cannot be captured."""


# ------------------------------------------------------------------ a small WebSocket client


def accept_key(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + GUID).encode("ascii")).digest()).decode("ascii")


def encode_frame(payload: bytes, opcode: int = 1, mask: bool = True) -> bytes:
    """One WebSocket frame. Clients must mask what they send."""
    head = bytes([0x80 | opcode])
    length = len(payload)
    flag = 0x80 if mask else 0
    if length < 126:
        head += bytes([flag | length])
    elif length < 65536:
        head += bytes([flag | 126]) + struct.pack("!H", length)
    else:
        head += bytes([flag | 127]) + struct.pack("!Q", length)
    if not mask:
        return head + payload
    key = os.urandom(4)
    return head + key + bytes(b ^ key[i % 4] for i, b in enumerate(payload))


class WebSocket:
    def __init__(self, url: str, timeout: float = 30.0) -> None:
        parsed = urlparse(url)
        if parsed.scheme != "ws":
            raise CaptureError(f"only ws:// addresses are supported, got {url}")
        self.sock = socket.create_connection((parsed.hostname, parsed.port or 80), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        request = (
            f"GET {path or '/'} HTTP/1.1\r\nHost: {parsed.hostname}:{parsed.port}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(request.encode("ascii"))
        header = b""
        while b"\r\n\r\n" not in header:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise CaptureError("the browser closed the connection during the handshake")
            header += chunk
        head, _, rest = header.partition(b"\r\n\r\n")
        text = head.decode("latin-1")
        if " 101 " not in text.split("\r\n")[0] or accept_key(key).lower() not in text.lower():
            raise CaptureError(f"the browser refused the WebSocket handshake: {text.splitlines()[0]}")
        self._buffer = rest
        self._partial = b""

    def _read(self, n: int) -> bytes:
        while len(self._buffer) < n:
            chunk = self.sock.recv(max(65536, n - len(self._buffer)))
            if not chunk:
                raise CaptureError("the browser closed the connection")
            self._buffer += chunk
        data, self._buffer = self._buffer[:n], self._buffer[n:]
        return data

    def send(self, text: str) -> None:
        self.sock.sendall(encode_frame(text.encode("utf-8")))

    def recv(self, timeout: float = 5.0) -> Optional[str]:
        """The next text message, or None if nothing arrives in time."""
        self.sock.settimeout(timeout)
        try:
            while True:
                first, second = self._read(2)
                opcode, masked, length = first & 0x0F, bool(second & 0x80), second & 0x7F
                if length == 126:
                    length = struct.unpack("!H", self._read(2))[0]
                elif length == 127:
                    length = struct.unpack("!Q", self._read(8))[0]
                key = self._read(4) if masked else b""
                payload = self._read(length)
                if masked:
                    payload = bytes(b ^ key[i % 4] for i, b in enumerate(payload))
                if opcode == 9:  # ping
                    self.sock.sendall(encode_frame(payload, 10))
                    continue
                if opcode == 8:
                    raise CaptureError("the browser closed the page")
                if opcode in (1, 2, 0):
                    self._partial += payload
                    if first & 0x80:
                        message, self._partial = self._partial, b""
                        return message.decode("utf-8", "replace")
        except socket.timeout:
            return None

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class DevTools:
    """Chrome DevTools protocol over a WebSocket: commands with replies, plus a queue of events."""

    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.next_id = 1
        self.events: List[Dict[str, Any]] = []

    def call(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: float = 30.0) -> Dict[str, Any]:
        call_id = self.next_id
        self.next_id += 1
        self.ws.send(json.dumps({"id": call_id, "method": method, "params": params or {}}))
        deadline = time.time() + timeout
        while time.time() < deadline:
            raw = self.ws.recv(min(2.0, max(0.1, deadline - time.time())))
            if raw is None:
                continue
            message = json.loads(raw)
            if message.get("id") == call_id:
                if "error" in message:
                    raise CaptureError(f"{method} failed: {message['error'].get('message')}")
                return message.get("result", {})
            if "method" in message:
                self.events.append(message)
        raise CaptureError(f"{method} did not answer in {timeout:.0f}s")

    def pump(self, timeout: float = 1.0) -> List[Dict[str, Any]]:
        """Wait up to `timeout` for events and return everything received so far."""
        raw = self.ws.recv(timeout)
        if raw is not None:
            message = json.loads(raw)
            if "method" in message:
                self.events.append(message)
        taken, self.events = self.events, []
        return taken


# ------------------------------------------------------------------ the page-side recorder

HOOK_SCRIPT = r"""
(() => {
  if (window.__capInstalled) return;
  window.__capInstalled = true;
  const send = (o) => { try { window.__cap(JSON.stringify(o)); } catch (e) {} };
  const b64 = (bytes) => { let s = ''; const step = 0x8000; for (let i = 0; i < bytes.length; i += step) s += String.fromCharCode.apply(null, bytes.subarray(i, i + step)); return btoa(s); };
  window.__startRec = (v) => {
    if (window.__recording) return false;
    const stream = v.captureStream ? v.captureStream() : null;
    if (!stream) { send({t: 'err', msg: 'cannot capture this video'}); return false; }
    const mime = ['video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus', 'video/webm'].find((m) => MediaRecorder.isTypeSupported(m));
    const rec = new MediaRecorder(stream, {mimeType: mime, videoBitsPerSecond: 12000000});
    rec.ondataavailable = async (e) => {
      if (!e.data || !e.data.size) return;
      const bytes = new Uint8Array(await e.data.arrayBuffer());
      for (let i = 0; i < bytes.length; i += %(chunk)d) send({t: 'rec', b64: b64(bytes.subarray(i, i + %(chunk)d))});
    };
    rec.onstop = () => send({t: 'stopped'});
    window.__recording = {rec, video: v};
    rec.start(1000);
    v.addEventListener('ended', () => { try { rec.stop(); } catch (e) {} send({t: 'ended'}); });
    send({t: 'started', duration: v.duration, w: v.videoWidth, h: v.videoHeight});
    return true;
  };
  // Start recording the moment a real video begins to play, so the first frames are kept.
  document.addEventListener('playing', (e) => {
    const v = e.target;
    if (v && v.tagName === 'VIDEO' && v.duration > 3 && !(v.currentTime > 2)) {
      try { window.__startRec(v); } catch (err) { send({t: 'err', msg: String(err)}); }
    }
  }, true);
})();
""" % {"chunk": CHUNK}

# Ask the page to play: press its own play button if it has one, otherwise play the video element.
PLAY_SCRIPT = r"""
(() => {
  if (window.__recording) return 'recording';
  const label = (b) => (b.getAttribute('aria-label') || b.innerText || '').trim();
  const btn = [...document.querySelectorAll('button,[role=button]')].find((b) => /^(play|watch|resume)\b/i.test(label(b)));
  if (btn) { btn.click(); return 'clicked'; }
  const v = document.querySelector('video');
  if (v) { v.muted = true; const p = v.play(); if (p && p.catch) p.catch(() => {}); return 'played'; }
  return 'nothing';
})()
"""

STOP_SCRIPT = r"""
(() => { const r = window.__recording; if (r && r.rec.state !== 'inactive') { try { r.rec.stop(); } catch (e) {} } return 'stopped'; })()
"""


# ------------------------------------------------------------------ Chrome


def find_chrome() -> Optional[str]:
    for path in CHROME_PATHS:
        if Path(path).is_file():
            return path
    for name in CHROME_NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Chrome:
    """A headless Chrome with a private profile, closed and deleted afterwards."""

    def __init__(self, binary: Optional[str] = None) -> None:
        self.binary = binary or find_chrome()
        if not self.binary:
            raise CaptureError("Chrome is not installed; page video capture needs it")
        self.port = _free_port()
        self.profile = Path(tempfile.mkdtemp(prefix="campaign-chrome-"))
        self.process: Optional[subprocess.Popen] = None

    def __enter__(self) -> "Chrome":
        cmd = [
            self.binary, "--headless=new", f"--remote-debugging-port={self.port}", "--remote-allow-origins=*",
            f"--user-data-dir={self.profile}", "--no-first-run", "--no-default-browser-check", "--mute-audio",
            "--autoplay-policy=no-user-gesture-required", "--window-size=1280,720", f"--user-agent={USER_AGENT}",
            "--disable-background-networking", "about:blank",
        ]
        self.process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/version", timeout=1).read()
                return self
            except (urllib.error.URLError, OSError):
                if self.process.poll() is not None:
                    raise CaptureError("Chrome stopped right after starting")
                time.sleep(0.3)
        raise CaptureError("Chrome did not open its DevTools port in time")

    def __exit__(self, *exc: Any) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.process.kill()
        shutil.rmtree(self.profile, ignore_errors=True)

    def new_page(self) -> str:
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/json/new?about:blank", method="PUT")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))["webSocketDebuggerUrl"]


# ------------------------------------------------------------------ what was recorded


class Recording:
    """What the page produced: recorded video chunks, and any media file it requested."""

    def __init__(self) -> None:
        self.chunks: List[bytes] = []
        self.ended = False
        self.started_at: Optional[float] = None
        self.duration = 0.0
        self.errors: List[str] = []
        self.media_urls: Dict[str, str] = {}  # url -> mime

    def on_binding(self, payload: str) -> None:
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            return
        if data.get("t") == "rec":
            try:
                self.chunks.append(base64.b64decode(data["b64"], validate=True))
            except (ValueError, KeyError):
                pass
        elif data.get("t") in ("ended", "stopped"):
            self.ended = True
        elif data.get("t") == "started":
            self.started_at = time.time()
            self.duration = float(data.get("duration") or 0)
        elif data.get("t") == "err":
            self.errors.append(str(data.get("msg")))

    def on_event(self, event: Dict[str, Any]) -> None:
        method, params = event.get("method"), event.get("params", {})
        if method == "Runtime.bindingCalled" and params.get("name") == "__cap":
            self.on_binding(params.get("payload", ""))
        elif method == "Network.responseReceived":
            response = params.get("response", {})
            mime = (response.get("mimeType") or "").lower()
            url = response.get("url", "")
            path = urlparse(url).path.lower()
            whole_file = response.get("status", 0) == 200 and (path.endswith((".mp4", ".webm", ".mov")) or mime in ("video/mp4", "video/webm"))
            playlist = response.get("status", 0) in (200, 206) and (path.endswith(".m3u8") or "mpegurl" in mime)
            if whole_file or playlist:
                self.media_urls[url] = mime

    @property
    def bytes_recorded(self) -> int:
        return sum(len(c) for c in self.chunks)


def _is_black(video: Path, samples: int = 4) -> bool:
    """True when sample frames are all (nearly) black, which is how protected video records."""
    from PIL import Image

    try:
        duration = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
            capture_output=True, text=True, check=True).stdout.strip() or 0)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return False
    brightest = 0.0
    for i in range(samples):
        frame = video.with_suffix(f".f{i}.png")
        at = max(0.0, duration * (i + 1) / (samples + 1))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{at:.2f}", "-i", str(video), "-frames:v", "1", "-vf", "scale=64:-1", str(frame)], capture_output=True)
        try:
            with Image.open(frame) as img:
                pixels = list(img.convert("L").getdata())
            brightest = max(brightest, sum(pixels) / max(len(pixels), 1))
        except OSError:
            pass
        finally:
            frame.unlink(missing_ok=True)
    return brightest < 6.0


def convert_recording(webm: Path, out: Path) -> Path:
    """Turn the browser's WebM recording into a normal MP4 (H.264 and AAC)."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(webm), "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out),
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise CaptureError(f"could not convert the recording: {getattr(exc, 'stderr', exc)}") from exc
    return out


def _save_media_file(url: str, referer: str, out: Path, max_bytes: int) -> Path:
    """A plain video file or HLS playlist the page loaded: let ffmpeg or urllib fetch it."""
    path = urlparse(url).path.lower()
    if path.endswith((".m3u8", ".mpd")):
        headers = f"Referer: {referer}\r\nUser-Agent: {USER_AGENT}\r\n"
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-headers", headers, "-i", url, "-c", "copy", "-bsf:a", "aac_adtstoasc", str(out)]
        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=600)
        except (OSError, subprocess.SubprocessError) as exc:
            raise CaptureError(f"could not save the stream: {getattr(exc, 'stderr', exc)}") from exc
        return out
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Referer": referer})
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, out.open("wb") as handle:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise CaptureError(f"the video is over the {max_bytes // (1 << 20)} MB cap")
                handle.write(chunk)
    except (urllib.error.URLError, TimeoutError) as exc:
        out.unlink(missing_ok=True)
        raise CaptureError(f"could not download {url[:70]}: {exc}") from exc
    return out


# ------------------------------------------------------------------ the capture itself


def capture_page(
    url: str,
    dest_dir: Path,
    max_seconds: float = 300.0,
    max_bytes: int = 400 * 1024 * 1024,
    name: Optional[str] = None,
    chrome: Optional[str] = None,
    allow_private: bool = False,
    prefer_file: bool = True,
    wait_for_video: float = 60.0,
) -> List[Path]:
    """Open the page and save the video it plays. Returns the saved files.

    A plain video file or HLS playlist that the page loads is downloaded as it is (`prefer_file`).
    Otherwise the video element is recorded in real time for up to `max_seconds`.
    """
    host = urlparse(url).hostname or ""
    if urlparse(url).scheme not in ("http", "https") or not (allow_private or download.is_public_host(host)):
        raise CaptureError(f"not a public web page: {url[:60]}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    recording = Recording()
    stem = name or hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    out = dest_dir / f"{stem}.mp4"
    with Chrome(chrome) as browser, tempfile.TemporaryDirectory(prefix="campaign-cap-") as tmp:
        ws = WebSocket(browser.new_page())
        try:
            dev = DevTools(ws)
            for domain in ("Page", "Network", "Runtime"):
                dev.call(f"{domain}.enable")
            dev.call("Runtime.addBinding", {"name": "__cap"})
            dev.call("Page.addScriptToEvaluateOnNewDocument", {"source": HOOK_SCRIPT})
            dev.call("Page.navigate", {"url": url})
            started = time.time()
            last_play, plays = 0.0, 0
            while time.time() - started < max_seconds + 60:
                for event in dev.pump(1.0):
                    recording.on_event(event)
                now = time.time()
                if prefer_file and recording.media_urls and recording.started_at is None and now - started > 8:
                    break  # a plain file was seen; no need to record
                if recording.started_at is None:
                    if now - started > wait_for_video:
                        break  # no playable video appeared
                    if now - started > 4 and now - last_play >= 5 and plays < 8:
                        last_play, plays = now, plays + 1
                        try:
                            dev.call("Runtime.evaluate", {"expression": PLAY_SCRIPT, "returnByValue": True}, timeout=10)
                        except CaptureError as exc:
                            log.debug("play attempt failed: %s", exc)
                    continue
                elapsed = now - recording.started_at
                limit = min(max_seconds, (recording.duration + 6) if recording.duration else max_seconds)
                if recording.ended or elapsed > limit or recording.bytes_recorded > max_bytes:
                    break
            if recording.started_at is not None and not recording.ended:
                try:
                    dev.call("Runtime.evaluate", {"expression": STOP_SCRIPT}, timeout=10)
                except CaptureError as exc:
                    log.debug("stop failed: %s", exc)
                end = time.time() + 6
                while time.time() < end:
                    for event in dev.pump(0.5):
                        recording.on_event(event)
            for event in dev.pump(0.5):
                recording.on_event(event)
        finally:
            ws.close()
        if prefer_file and recording.media_urls and not recording.bytes_recorded:
            for media_url in recording.media_urls:
                try:
                    return [_save_media_file(media_url, url, out, max_bytes)]
                except CaptureError as exc:
                    log.warning("%s", exc)
        if recording.bytes_recorded < 5000:
            why = f" ({recording.errors[0]})" if recording.errors else ""
            raise CaptureError(f"the page played no video that could be saved{why}")
        webm = Path(tmp) / "recording.webm"
        webm.write_bytes(b"".join(recording.chunks))
        converted = convert_recording(webm, out)
        if _is_black(converted):
            converted.unlink(missing_ok=True)
            raise CaptureError("the recording is black: the video is protected (DRM) and cannot be saved this way")
        return [converted]
