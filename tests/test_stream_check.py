import contextlib
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import advisor, auto, download, ocr, sourcing  # noqa: E402
from campaign_to_video.models import CampaignSpec  # noqa: E402
from campaign_to_video.sourcing import Found  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def found(vid="a"):
    return Found("youtube", vid, f"https://www.youtube.com/watch?v={vid}", "Show sad scenes compilation", "c", 600.0, 1000)


class SampleCheckTests(unittest.TestCase):
    def test_too_few_frames_is_reported_as_not_looked(self):
        self.assertEqual(ocr.check_samples([]), (False, None))
        with mock.patch.object(ocr, "sample_frames", return_value=[]):
            self.assertEqual(ocr.check_samples([Path("a.mp4")]), (False, None))

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
    def test_a_logo_in_the_pieces_refuses_the_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            pieces = []
            for i in range(4):
                path = Path(tmp) / f"piece-{i}.mp4"
                logo = ",".join(f"drawbox=x={540 + k * 10}:y=320:w=6:h=26:c=white:t=fill" for k in range(8))
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"mandelbrot=size=640x360:rate=10:start_scale={3 / (i + 1)}",
                                "-t", "15", "-vf", f"{logo}", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
                pieces.append(path)
            looked, why = ocr.check_samples(pieces, subtitles=False)
        self.assertTrue(looked)
        self.assertIn("watermark", why or "")


class SampleDownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_only_short_sections_are_asked_for(self):
        seen = []

        def runner(cmd):
            seen.append(cmd)
            (self.tmp / "piece-90.mp4").write_bytes(b"x")
            return ""

        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            pieces = sourcing.download_samples(found(), self.tmp, runner)
        self.assertEqual([p.name for p in pieces], ["piece-90.mp4"])
        self.assertEqual(seen[0].count("--download-sections"), 4)
        self.assertIn("*90-105", seen[0])
        self.assertEqual(seen[0][-1], found().url)

    def test_a_refusal_gives_no_pieces_and_says_so(self):
        def broken(cmd):
            raise sourcing.SourcingError("blocked")

        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]), self.assertLogs("campaign_to_video.sourcing", level="WARNING"):
            self.assertEqual(sourcing.download_samples(found(), self.tmp, broken), [])

    def test_a_short_video_is_just_downloaded(self):
        item = found()
        item.duration = 60.0
        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            self.assertEqual(sourcing.download_samples(item, self.tmp, lambda c: self.fail("asked")), [])


class PrecheckTests(unittest.TestCase):
    def test_a_refused_video_is_never_downloaded(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        got = []

        def downloader(item, folder, max_bytes):
            got.append(item.id)
            (folder / f"{item.id}.mp4").write_bytes(b"x")
            return [folder / f"{item.id}.mp4"]

        with self.assertLogs("campaign_to_video.sourcing", level="WARNING") as logs:
            sourcing.find_footage(
                CampaignSpec(name="x"), tmp, 1, queries=["q"], searcher=lambda q, p, n: [found("bad"), found("good")],
                downloader=downloader, inspector=lambda i: i, precheck=lambda i: "it has a watermark" if i.id == "bad" else None,
            )
        self.assertEqual(got, ["good"])
        self.assertTrue(any("not downloading" in line for line in logs.output))

    def test_the_check_exists_only_when_the_rules_refuse_something(self):
        self.assertIsNone(auto._stream_check(Path("c"), {}))
        check = auto._stream_check(Path("c"), {"no_watermarks": True})
        with mock.patch.object(sourcing, "download_samples", return_value=[]), self.assertLogs("campaign_to_video", level="WARNING") as logs:
            self.assertIsNone(check(found()))
        self.assertTrue(any("not checked before download" in line for line in logs.output))


class CampaignFootageTests(unittest.TestCase):
    """Footage the campaign gives is never refused for its own logos or subtitles."""

    def test_the_final_check_accepts_logos_on_campaign_footage(self):
        asked = []

        class Helper:
            def judge(self, video, question, step):
                asked.append(question)
                return True, ""

            def status(self, *a):
                pass

        own = auto.Made(Path("a"), Path("b"), Path("c"), 1.0, True, [], "", provided=True)
        searched = auto.Made(Path("a"), Path("b"), Path("c"), 1.0, True, [], "")
        with mock.patch.object(auto, "make_advisor", return_value=Helper()):
            auto._review(mock.Mock(), [own, searched], "goal")
        self.assertIn("are fine", asked[0])
        self.assertNotIn("are fine", asked[1])
        self.assertIn("campaign's own footage", advisor.PROVIDED_QUESTION)

    def test_brief_footage_is_never_put_through_the_source_rules(self):
        args = mock.Mock(no_download=False, footage_dir=None, find=False, no_find=False, link_limit=3, max_mb=100, files_per_folder=3, count=1)
        spec = CampaignSpec(name="x", allowed_formats=["clipping"], footage_links=["https://example.com/a.mp4"])
        with mock.patch.object(auto.pick, "scan_clips", return_value=[]), mock.patch.object(auto.download, "plan_downloads", return_value=[]), \
                mock.patch.object(auto, "_picture_verifier") as verifier, mock.patch.object(auto, "_stream_check") as precheck, \
                mock.patch.object(auto, "_search_footage") as search, contextlib.redirect_stdout(io.StringIO()):
            auto._get_footage(args, spec, Path("f"))
        verifier.assert_not_called()
        precheck.assert_not_called()
        search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
