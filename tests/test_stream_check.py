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


class CheckStreamTests(unittest.TestCase):
    def frames(self, n):
        return [object()] * n

    def test_a_mark_in_the_stream_refuses_the_video_before_download(self):
        with mock.patch.object(ocr, "mark_frames", return_value=self.frames(36)), mock.patch.object(ocr, "fixed_mark", return_value=(True, "bottom-right")):
            self.assertIn("watermark", ocr.check_stream("https://x", 600, subtitles=False))

    def test_subtitles_in_the_stream_refuse_it(self):
        with mock.patch.object(ocr, "sample_frames", return_value=[Path("f")] * 10), mock.patch.object(ocr, "burned_subtitles", return_value=(True, "4 of 10")):
            self.assertIn("subtitles", ocr.check_stream("https://x", 600, marks=False))

    def test_a_stream_that_cannot_be_sampled_is_left_to_the_check_after_download(self):
        with mock.patch.object(ocr, "mark_frames", return_value=self.frames(5)), mock.patch.object(ocr, "sample_frames", return_value=[]):
            self.assertIsNone(ocr.check_stream("https://x", 600))  # too few frames to judge
        with mock.patch.object(ocr, "mark_frames", side_effect=ocr.OcrError("no")), mock.patch.object(ocr, "sample_frames", side_effect=OSError("no")):
            self.assertIsNone(ocr.check_stream("https://x", 600))
        self.assertIsNone(ocr.check_stream("", 600))
        self.assertIsNone(ocr.check_stream("https://x", 0))

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
    def test_frames_are_taken_from_an_address_not_a_whole_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "v.mp4"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=10:duration=30", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)], check=True)
            (Path(tmp) / "out").mkdir()
            frames = ocr.sample_frames(str(src), Path(tmp) / "out", 12, 30.0)
            self.assertEqual(len(frames), 12)


class StreamAddressTests(unittest.TestCase):
    def test_the_address_comes_from_yt_dlp(self):
        seen = []

        def runner(cmd):
            seen.append(cmd)
            return "https://rr.googlevideo.com/videoplayback?x=1\n"

        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            self.assertTrue(sourcing.stream_address(found(), runner).startswith("https://rr."))
        self.assertIn("-g", seen[0])

    def test_no_address_on_failure_or_odd_output(self):
        def broken(cmd):
            raise sourcing.SourcingError("blocked")

        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            self.assertEqual(sourcing.stream_address(found(), broken), "")
            self.assertEqual(sourcing.stream_address(found(), lambda c: "file:///etc/passwd"), "")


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
        with mock.patch.object(sourcing, "stream_address", return_value=""):
            self.assertIsNone(check(found()))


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
