import base64
import http.server
import json
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import capture, download, sourcing  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
HAS_CHROME = capture.find_chrome() is not None
TUDUM = "https://www.netflix.com/tudum/videos/narnia-the-magicians-nephew-trailer-aslan"


def decode_client_frame(data: bytes):
    """Read one masked frame as a server would. Returns (opcode, payload)."""
    opcode = data[0] & 0x0F
    length = data[1] & 0x7F
    pos = 2
    if length == 126:
        length = struct.unpack("!H", data[2:4])[0]
        pos = 4
    elif length == 127:
        length = struct.unpack("!Q", data[2:10])[0]
        pos = 10
    key = data[pos : pos + 4]
    body = data[pos + 4 : pos + 4 + length]
    return opcode, bytes(b ^ key[i % 4] for i, b in enumerate(body))


def server_frame(payload: bytes, opcode: int = 1, fin: bool = True) -> bytes:
    """A frame as a server sends it: not masked."""
    head = bytes([(0x80 if fin else 0) | opcode])
    n = len(payload)
    if n < 126:
        head += bytes([n])
    elif n < 65536:
        head += bytes([126]) + struct.pack("!H", n)
    else:
        head += bytes([127]) + struct.pack("!Q", n)
    return head + payload


def socket_websocket():
    """A WebSocket object wired to a local socket pair; returns (ws, the other end)."""
    left, right = socket.socketpair()
    ws = capture.WebSocket.__new__(capture.WebSocket)
    ws.sock, ws._buffer, ws._partial = left, b"", b""
    return ws, right


class WebSocketCleanup(unittest.TestCase):
    def pair(self):
        ws, other = socket_websocket()
        self.addCleanup(ws.close)
        self.addCleanup(other.close)
        return ws, other


class WebSocketTests(WebSocketCleanup):
    def test_accept_key_matches_the_rfc_example(self):
        self.assertEqual(capture.accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")

    def test_frames_round_trip_at_every_length_form(self):
        for size in (0, 5, 125, 126, 5000, 70000):
            with self.subTest(size=size):
                payload = bytes(range(256)) * (size // 256) + bytes(range(size % 256))
                opcode, body = decode_client_frame(capture.encode_frame(payload))
                self.assertEqual((opcode, body), (1, payload))

    def test_client_frames_are_masked(self):
        self.assertTrue(capture.encode_frame(b"hello")[1] & 0x80)

    def test_receives_text_and_joins_fragments(self):
        ws, other = self.pair()
        other.sendall(server_frame(b"hel", fin=False) + server_frame(b"lo", opcode=0))
        self.assertEqual(ws.recv(1), "hello")
        big = server_frame(b"x" * 70000)  # larger than the socket buffer, so send it from another thread
        sender = threading.Thread(target=other.sendall, args=(big,))
        sender.start()
        self.assertEqual(ws.recv(5), "x" * 70000)
        sender.join()

    def test_answers_a_ping_and_keeps_reading(self):
        ws, other = self.pair()
        other.sendall(server_frame(b"p", opcode=9) + server_frame(b"after"))
        self.assertEqual(ws.recv(1), "after")
        reply = other.recv(100)
        self.assertEqual(decode_client_frame(reply), (10, b"p"))

    def test_times_out_with_none(self):
        ws, _other = self.pair()
        self.assertIsNone(ws.recv(0.05))

    def test_close_frame_and_dropped_connection_are_errors(self):
        ws, other = self.pair()
        other.sendall(server_frame(b"", opcode=8))
        with self.assertRaises(capture.CaptureError):
            ws.recv(1)
        ws2, other2 = self.pair()
        other2.close()
        with self.assertRaises(capture.CaptureError):
            ws2.recv(1)

    def test_only_plain_ws_addresses(self):
        with self.assertRaises(capture.CaptureError):
            capture.WebSocket("wss://example.com/x")


class FakeSocket:
    """Stands in for a WebSocket: replies to commands and can queue events first."""

    def __init__(self, replies=None, queued=None):
        self.sent, self.queue, self.replies = [], list(queued or []), replies or {}

    def send(self, text):
        message = json.loads(text)
        self.sent.append(message)
        reply = self.replies.get(message["method"], {"result": {}})
        self.queue.append(json.dumps({"id": message["id"], **reply}))

    def recv(self, timeout=5.0):
        return self.queue.pop(0) if self.queue else None


class DevToolsTests(unittest.TestCase):
    def test_call_returns_the_result_and_keeps_events(self):
        event = json.dumps({"method": "Network.responseReceived", "params": {}})
        dev = capture.DevTools(FakeSocket({"Page.navigate": {"result": {"frameId": "f1"}}}, queued=[event]))
        self.assertEqual(dev.call("Page.navigate", {"url": "https://example.com"}), {"frameId": "f1"})
        self.assertEqual(len(dev.events), 1)
        self.assertEqual(dev.pump(0.01)[0]["method"], "Network.responseReceived")
        self.assertEqual(dev.events, [])

    def test_ids_increase_and_errors_are_raised_with_the_method(self):
        sock = FakeSocket({"Page.bad": {"error": {"message": "nope"}}})
        dev = capture.DevTools(sock)
        dev.call("Page.enable")
        with self.assertRaises(capture.CaptureError) as ctx:
            dev.call("Page.bad")
        self.assertIn("Page.bad failed: nope", str(ctx.exception))
        self.assertEqual([m["id"] for m in sock.sent], [1, 2])

    def test_a_silent_browser_times_out(self):
        dev = capture.DevTools(FakeSocket())
        dev.ws.send = lambda text: None
        with self.assertRaises(capture.CaptureError):
            dev.call("Page.enable", timeout=0.3)


class RecordingTests(unittest.TestCase):
    def binding(self, data):
        return {"method": "Runtime.bindingCalled", "params": {"name": "__cap", "payload": json.dumps(data)}}

    def response(self, url, mime, status=200):
        return {"method": "Network.responseReceived", "params": {"response": {"url": url, "mimeType": mime, "status": status}}}

    def test_chunks_are_joined_in_order_and_flags_set(self):
        rec = capture.Recording()
        rec.on_event(self.binding({"t": "started", "duration": 12.5}))
        for part in (b"abc", b"def"):
            rec.on_event(self.binding({"t": "rec", "b64": base64.b64encode(part).decode()}))
        self.assertEqual(b"".join(rec.chunks), b"abcdef")
        self.assertEqual((rec.bytes_recorded, rec.duration, rec.ended), (6, 12.5, False))
        self.assertIsNotNone(rec.started_at)
        rec.on_event(self.binding({"t": "ended"}))
        self.assertTrue(rec.ended)

    def test_bad_messages_are_ignored_and_errors_kept(self):
        rec = capture.Recording()
        rec.on_binding("not json")
        rec.on_binding(json.dumps({"t": "rec", "b64": "***"}))
        rec.on_event(self.binding({"t": "err", "msg": "cannot capture this video"}))
        rec.on_event({"method": "Runtime.bindingCalled", "params": {"name": "other", "payload": "{}"}})
        self.assertEqual(rec.chunks, [])
        self.assertEqual(rec.errors, ["cannot capture this video"])

    def test_whole_files_and_playlists_are_noted_but_pieces_and_images_are_not(self):
        rec = capture.Recording()
        rec.on_event(self.response("https://cdn.example.com/a.mp4", "video/mp4"))
        rec.on_event(self.response("https://cdn.example.com/p.m3u8", "application/vnd.apple.mpegurl", 206))
        rec.on_event(self.response("https://cdn.example.com/range.mp4", "video/mp4", 206))
        rec.on_event(self.response("https://cdn.example.com/pic.jpg", "image/jpeg"))
        rec.on_event(self.response("https://cdn.example.com/seg.m4s", "video/mp4", 206))
        self.assertEqual(sorted(rec.media_urls), ["https://cdn.example.com/a.mp4", "https://cdn.example.com/p.m3u8"])


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
class MediaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def make(self, name, source, seconds=3):
        path = self.tmp / name
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"{source}size=320x180:rate=24:duration={seconds}",
             "-f", "lavfi", "-i", f"sine=duration={seconds}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
            check=True,
        )
        return path

    def test_black_video_is_detected_and_a_picture_is_not(self):
        self.assertTrue(capture._is_black(self.make("black.mp4", "color=c=black:")))
        self.assertFalse(capture._is_black(self.make("test.mp4", "testsrc2=")))

    def test_recording_converts_to_h264_and_aac(self):
        out = capture.convert_recording(self.make("in.mp4", "testsrc2="), self.tmp / "out.mp4")
        info = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout
        self.assertEqual(sorted(info.split()), ["aac", "h264"])

    def test_a_broken_recording_is_a_clear_error(self):
        bad = self.tmp / "bad.webm"
        bad.write_bytes(b"not a video")
        with self.assertRaises(capture.CaptureError):
            capture.convert_recording(bad, self.tmp / "out.mp4")


class GuardTests(unittest.TestCase):
    def test_only_public_web_pages(self):
        for url in ("file:///etc/passwd", "ftp://example.com/x", "http://localhost/x", "http://127.0.0.1:9/x", "http://192.168.1.5/x"):
            with self.subTest(url=url):
                with self.assertRaises(capture.CaptureError):
                    capture.capture_page(url, Path(tempfile.mkdtemp()))

    def test_no_chrome_gives_a_clear_error(self):
        with mock.patch.object(capture, "find_chrome", return_value=None), mock.patch.object(download, "is_public_host", return_value=True):
            with self.assertRaises(capture.CaptureError) as ctx:
                capture.capture_page("https://example.com/v", Path(tempfile.mkdtemp()))
        self.assertIn("Chrome is not installed", str(ctx.exception))


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@unittest.skipUnless(HAS_FFMPEG and HAS_CHROME, "needs ffmpeg and Chrome")
class RealChromeTests(unittest.TestCase):
    """A real headless Chrome on a page of this machine: no outside network."""

    @classmethod
    def setUpClass(cls):
        cls.site = Path(tempfile.mkdtemp())
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=4", "-f", "lavfi",
             "-i", "sine=duration=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(cls.site / "clip.mp4")],
            check=True,
        )
        (cls.site / "blob.html").write_text(
            "<video id=v muted playsinline width=320></video><script>"
            "fetch('clip.mp4').then(r=>r.blob()).then(b=>{const v=document.getElementById('v');v.src=URL.createObjectURL(b);v.play();});</script>"
        )
        # a page whose player starts only when its own play button is pressed
        (cls.site / "button.html").write_text(
            "<video id=v muted playsinline width=320></video><button aria-label='Play trailer' onclick=\"document.getElementById('v').play()\">Play</button>"
            "<script>fetch('clip.mp4').then(r=>r.blob()).then(b=>{document.getElementById('v').src=URL.createObjectURL(b);});</script>"
        )
        (cls.site / "none.html").write_text("<p>no video here</p>")
        handler = lambda *a, **k: QuietHandler(*a, directory=str(cls.site), **k)  # noqa: E731
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        shutil.rmtree(cls.site, ignore_errors=True)

    def grab(self, page, **kw):
        out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, out, True)
        return capture.capture_page(f"http://127.0.0.1:{self.port}/{page}", out, name="clip", allow_private=True, prefer_file=False, **kw)

    def probe(self, path):
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration", "-of", "json", str(path)], capture_output=True, text=True).stdout
        data = json.loads(out)
        return sorted(s["codec_type"] for s in data["streams"]), float(data["format"]["duration"])

    def test_records_a_video_the_page_plays_by_itself(self):
        files = self.grab("blob.html", max_seconds=30)
        kinds, seconds = self.probe(files[0])
        self.assertEqual(kinds, ["audio", "video"])
        self.assertGreater(seconds, 3.0)
        self.assertLess(seconds, 5.5)

    def test_presses_the_pages_own_play_button(self):
        files = self.grab("button.html", max_seconds=30)
        self.assertEqual(self.probe(files[0])[0], ["audio", "video"])

    def test_a_page_with_no_video_is_an_error(self):
        with self.assertRaises(capture.CaptureError) as ctx:
            capture.capture_page(f"http://127.0.0.1:{self.port}/none.html", Path(tempfile.mkdtemp()), max_seconds=5, allow_private=True, prefer_file=False, wait_for_video=7)
        self.assertIn("no video", str(ctx.exception))


class PageVideoLinkTests(unittest.TestCase):
    def test_only_tudum_video_pages_are_recorded(self):
        self.assertTrue(download.is_page_video(TUDUM))
        self.assertTrue(download.is_page_video("https://netflix.com/tudum/videos/some-clip"))
        for url in ("https://www.netflix.com/tudum/videos", "https://www.netflix.com/tudum/videos/", "https://www.netflix.com/title/80100172",
                    "https://example.com/tudum/videos/x", "https://www.netflix.com.evil.example/tudum/videos/x"):
            with self.subTest(url=url):
                self.assertFalse(download.is_page_video(url))

    def test_classify_marks_it_supported_only_with_chrome(self):
        with mock.patch.object(capture, "find_chrome", return_value="/x/chrome"):
            cand = download.classify(TUDUM)
        self.assertEqual((cand.kind, cand.supported), ("page", True))
        with mock.patch.object(capture, "find_chrome", return_value=None):
            cand = download.classify(TUDUM)
        self.assertEqual((cand.kind, cand.supported), ("page", False))
        self.assertIn("Chrome", cand.note)

    def test_download_records_the_page_and_checks_the_file(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        called = {}

        def fake_capture(url, dest, max_bytes=0, name=None, **kw):
            called.update(url=url, name=name)
            path = Path(dest) / f"{name}.mp4"
            path.write_bytes(b"x")
            return [path]

        cand = download.Candidate(TUDUM, "page", True)
        with mock.patch.object(capture, "capture_page", fake_capture), mock.patch.object(download, "_validated", lambda files: (files, [])):
            files = download.download(cand, tmp)
        self.assertEqual(called["name"], "narnia-the-magicians-nephew-trailer-aslan")
        self.assertEqual([f.name for f in files], ["narnia-the-magicians-nephew-trailer-aslan.mp4"])

    def test_capture_failure_becomes_a_download_error(self):
        def boom(*a, **k):
            raise capture.CaptureError("the recording is black")

        with mock.patch.object(capture, "capture_page", boom):
            with self.assertRaises(download.DownloadError) as ctx:
                download.download(download.Candidate(TUDUM, "page", True), Path(tempfile.mkdtemp()))
        self.assertIn("the recording is black", str(ctx.exception))


class TudumSearchTests(unittest.TestCase):
    PAGE = """<table>
<tr><td><a rel="nofollow" href="https://www.netflix.com/tudum/videos/narnia-trailer" class='result-link'>Watch the Narnia Trailer | Netflix Tudum</a></td></tr>
<tr><td class='result-snippet'>A trailer for Narnia.</td></tr>
<tr><td><a rel="nofollow" href="https://www.netflix.com/title/80100172" class='result-link'>Squid Game | Netflix</a></td></tr>
<tr><td><a rel="nofollow" href="https://www.netflix.com/tudum/articles/news" class='result-link'>An article</a></td></tr>
<tr><td><a rel="nofollow" href="https://www.netflix.com/tudum/videos/you-finale" class='result-link'>You Finale</a></td></tr>
</table>"""

    def test_only_video_pages_come_back_marked_official(self):
        seen = []

        def page(query):
            seen.append(query)
            return self.PAGE

        results = sourcing.tudum_search("goodbye scene", 5, search_page=page)
        self.assertEqual(seen, ["site:netflix.com/tudum/videos goodbye scene"])
        self.assertEqual([r.id for r in results], ["narnia-trailer", "you-finale"])
        self.assertEqual(results[0].title, "Watch the Narnia Trailer")
        self.assertTrue(all(r.official and r.provider == "tudum" for r in results))

    def test_respects_the_per_query_limit(self):
        self.assertEqual(len(sourcing.tudum_search("x", 1, search_page=lambda q: self.PAGE)), 1)

    def test_tudum_runs_only_with_chrome_and_uses_the_first_phrases(self):
        with mock.patch.object(download, "_ytdlp_command", return_value=None), mock.patch.object(capture, "find_chrome", return_value="/c"):
            self.assertEqual(sourcing.available_providers(), ["tudum", "web"])
        with mock.patch.object(download, "_ytdlp_command", return_value=["y"]), mock.patch.object(capture, "find_chrome", return_value=None):
            self.assertEqual(sourcing.available_providers(), ["youtube", "studios", "web"])
        calls = []
        with mock.patch.dict(sourcing.PROVIDERS, {"tudum": lambda q, n: calls.append(q) or []}):
            sourcing.search_all(["a", "b", "c"], ["tudum"])
        self.assertEqual(calls, ["a", "b"])


if __name__ == "__main__":
    unittest.main()
