import argparse
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import cli, download  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
CID = "11111111-2222-3333-4444-555555555555"


class FakeResponse:
    def __init__(self, body=b"", headers=None):
        self._buf = io.BytesIO(body)
        self.headers = headers or {}

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def opener_for(body, headers=None):
    calls = []

    def opener(req):
        calls.append((req.get_method(), req.full_url))
        return FakeResponse(body, headers)

    opener.calls = calls
    return opener


class ClassifyTests(unittest.TestCase):
    def kinds(self, url):
        return download.classify(url).kind

    def test_kinds(self):
        self.assertEqual(self.kinds("https://drive.google.com/file/d/ABC123/view?usp=sharing"), "drive_file")
        self.assertEqual(self.kinds("https://drive.google.com/open?id=ABC123"), "drive_file")
        self.assertEqual(self.kinds("https://drive.google.com/drive/folders/XYZ"), "drive_folder")
        self.assertEqual(self.kinds("https://www.dropbox.com/scl/fo/abc/def?rlkey=k&dl=0"), "dropbox_folder")
        self.assertEqual(self.kinds("https://www.dropbox.com/scl/fi/abc/clip.mp4?rlkey=k"), "dropbox_file")
        self.assertEqual(self.kinds("https://youtu.be/AAA"), "youtube")
        self.assertEqual(self.kinds("https://www.dropbox.com/x/clip.mp4"), "direct")

    def test_folders_and_unknown_hosts_are_not_supported(self):
        self.assertFalse(download.classify("https://drive.google.com/drive/folders/XYZ").supported)
        c = download.classify("https://evil.example.com/clip.mp4")
        self.assertEqual((c.kind, c.supported), ("unsupported", False))

    def test_http_is_refused(self):
        c = download.classify("http://www.dropbox.com/scl/fi/abc/clip.mp4")
        self.assertFalse(c.supported)
        self.assertIn("https", c.note)

    def test_youtube_needs_ytdlp(self):
        with mock.patch("campaign_to_video.download.shutil.which", return_value=None):
            c = download.classify("https://youtu.be/AAA")
        self.assertFalse(c.supported)
        self.assertIn("yt-dlp", c.note)
        with mock.patch("campaign_to_video.download.shutil.which", return_value="/usr/bin/yt-dlp"):
            self.assertTrue(download.classify("https://youtu.be/AAA").supported)

    def test_request_urls(self):
        drive = download.request_url(download.classify("https://drive.google.com/file/d/ABC123/view"))
        self.assertIn("id=ABC123", drive)
        self.assertTrue(drive.startswith("https://drive.usercontent.google.com/"))
        box = download.request_url(download.classify("https://www.dropbox.com/scl/fi/a/b.mp4?rlkey=k&dl=0"))
        self.assertIn("dl=1", box)
        self.assertNotIn("dl=0", box)


class NameTests(unittest.TestCase):
    def test_sanitise_blocks_traversal(self):
        self.assertEqual(download.sanitise_name("../../etc/passwd.mp4", "x"), "passwd.mp4")
        self.assertEqual(download.sanitise_name("a\\b\\c.mp4", "x"), "c.mp4")
        self.assertEqual(download.sanitise_name("..", "fallback.mp4"), "fallback.mp4")
        self.assertEqual(download.sanitise_name("we$ird na<me>.mp4", "x"), "we_ird na_me_.mp4")


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are required")
class DownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls.tmp.name) / "v.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=15:duration=1",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", str(cls.video)],
            check=True,
        )
        cls.video_bytes = cls.video.read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self._dest = tempfile.TemporaryDirectory()
        self.dest = Path(self._dest.name) / "footage"

    def tearDown(self):
        self._dest.cleanup()

    def test_direct_download_uses_header_filename_and_validates(self):
        cand = download.classify("https://www.dropbox.com/scl/fi/a/b.mp4?rlkey=k")
        opener = opener_for(self.video_bytes, {"Content-Type": "video/mp4", "Content-Disposition": 'attachment; filename="../Clip One.mp4"'})
        files = download.download(cand, self.dest, opener=opener)
        self.assertEqual([f.name for f in files], ["Clip One.mp4"])
        self.assertEqual(files[0].parent, self.dest)
        self.assertEqual(opener.calls[0][0], "GET")

    def test_html_page_is_rejected(self):
        cand = download.classify("https://drive.google.com/file/d/ABC123/view")
        opener = opener_for(b"<html>quota exceeded</html>", {"Content-Type": "text/html; charset=utf-8"})
        with self.assertRaises(download.DownloadError):
            download.download(cand, self.dest, opener=opener)

    def test_declared_size_over_cap(self):
        cand = download.classify("https://www.dropbox.com/scl/fi/a/b.mp4")
        opener = opener_for(b"x", {"Content-Length": str(10 * 1024 * 1024)})
        with self.assertRaises(download.DownloadError) as ctx:
            download.download(cand, self.dest, max_bytes=1024 * 1024, opener=opener)
        self.assertIn("cap", str(ctx.exception))

    def test_streamed_size_over_cap_removes_partial_file(self):
        cand = download.classify("https://www.dropbox.com/scl/fi/a/b.mp4")
        opener = opener_for(b"x" * (3 * 1024 * 1024), {"Content-Type": "video/mp4"})
        with self.assertRaises(download.DownloadError):
            download.download(cand, self.dest, max_bytes=1024 * 1024, opener=opener)
        self.assertEqual(list(self.dest.glob("*")), [])

    def test_non_video_content_is_deleted(self):
        cand = download.classify("https://www.dropbox.com/scl/fi/a/b.mp4")
        opener = opener_for(b"this is not a video", {"Content-Type": "video/mp4"})
        with self.assertRaises(download.DownloadError):
            download.download(cand, self.dest, opener=opener)
        self.assertEqual(list(self.dest.glob("*")), [])

    def test_zip_keeps_only_flat_videos(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("folder/clip1.mp4", self.video_bytes)
            zf.writestr("../evil.mp4", self.video_bytes)
            zf.writestr("run.sh", "echo hi")
            zf.writestr("notes.txt", "text")
        cand = download.classify("https://www.dropbox.com/scl/fo/abc/def?rlkey=k")
        files = download.download(cand, self.dest, opener=opener_for(buf.getvalue(), {"Content-Type": "application/zip", "Content-Disposition": 'attachment; filename="pack.zip"'}))
        names = sorted(f.name for f in files)
        self.assertEqual(names, ["clip1.mp4", "evil.mp4"])
        self.assertTrue(all(f.parent == self.dest for f in files))
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()), names)  # zip removed, no scripts kept
        self.assertFalse((self.dest.parent / "evil.mp4").exists())

    def test_empty_folder_is_explained(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("Shared Folder/", "")  # what Dropbox sends for an empty shared folder
        cand = download.classify("https://www.dropbox.com/scl/fo/abc/def?rlkey=k")
        with self.assertRaises(download.DownloadError) as ctx:
            download.download(cand, self.dest, opener=opener_for(buf.getvalue(), {"Content-Type": "application/zip"}))
        self.assertIn("empty", str(ctx.exception))
        self.assertEqual(list(self.dest.glob("*")), [])

    def test_folder_without_videos_names_what_it_holds(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("notes.txt", "text")
            zf.writestr("brief.pdf", "pdf")
        cand = download.classify("https://www.dropbox.com/scl/fo/abc/def?rlkey=k")
        with self.assertRaises(download.DownloadError) as ctx:
            download.download(cand, self.dest, opener=opener_for(buf.getvalue(), {"Content-Type": "application/zip"}))
        message = str(ctx.exception)
        self.assertIn("2 file(s) but no video files", message)
        self.assertIn(".pdf", message)
        self.assertIn(".txt", message)

    def test_name_collisions_get_suffix(self):
        cand = download.classify("https://www.dropbox.com/scl/fi/a/b.mp4")
        headers = {"Content-Type": "video/mp4", "Content-Disposition": 'attachment; filename="same.mp4"'}
        first = download.download(cand, self.dest, opener=opener_for(self.video_bytes, headers))
        second = download.download(cand, self.dest, opener=opener_for(self.video_bytes, headers))
        self.assertNotEqual(first[0], second[0])

    def test_unsupported_candidate_refused(self):
        with self.assertRaises(download.DownloadError):
            download.download(download.classify("https://drive.google.com/drive/folders/XYZ"), self.dest)

    def test_head_size(self):
        cand = download.classify("https://www.dropbox.com/scl/fi/a/b.mp4")
        opener = opener_for(b"", {"Content-Length": "2048"})
        self.assertEqual(download.head_size(cand, opener), 2048)
        self.assertEqual(opener.calls[0][0], "HEAD")
        self.assertIsNone(download.head_size(download.classify("https://drive.google.com/file/d/A/view"), opener))


class FootageCommandTests(unittest.TestCase):
    def page(self):
        detail = {
            "id": CID,
            "name": "Example",
            "description": "Clip the show.",
            "configuration": {
                "content": {"contentTypes": [{"name": "Clipping"}], "guidelines": "Official footage only"},
                "referenceMaterial": [
                    {"mediaType": "external", "url": "https://drive.google.com/file/d/ABC123/view"},
                    {"mediaType": "external", "url": "https://drive.google.com/drive/folders/FOLDER1"},
                ],
                "payoutModel": [{"platform": "tiktok", "rate": 100, "minPayout": 100, "maxPayout": 1000}],
            },
        }
        queries = [{"queryKey": ["campaigns", "detail", CID], "state": {"data": detail}}]
        flight = '0:{"state":{"queries":' + json.dumps(queries) + "}}"
        return "<script>self.__next_f.push([1," + json.dumps(flight) + "])</script>"

    def args(self, tmp, **kw):
        page = Path(tmp) / "page.html"
        page.write_text(self.page(), encoding="utf-8")
        base = dict(url=f"https://example.com/c/campaigns/{CID}", html=page, cache=Path(tmp) / "cache", yes=False, max_mb=10, limit=3)
        base.update(kw)
        return argparse.Namespace(**base)

    def test_dry_run_downloads_nothing(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(download, "download", side_effect=AssertionError("must not download")):
            self.assertEqual(cli.footage(self.args(tmp)), 0)
            self.assertFalse((Path(tmp) / "cache" / "footage").exists())

    def test_yes_downloads_only_supported_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "got.mp4"
            fake.write_bytes(b"x")
            with mock.patch.object(download, "download", return_value=[fake]) as dl:
                self.assertEqual(cli.footage(self.args(tmp, yes=True)), 0)
            self.assertEqual(dl.call_count, 1)  # the Drive folder is skipped
            self.assertEqual(dl.call_args[0][0].kind, "drive_file")

    def test_yes_with_all_failures_returns_error_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(download, "download", side_effect=download.DownloadError("nope")):
                self.assertEqual(cli.footage(self.args(tmp, yes=True)), 6)


if __name__ == "__main__":
    unittest.main()
