import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import qa, transcribe  # noqa: E402
from campaign_to_video.models import CampaignSpec, VideoPlan  # noqa: E402

ITEMS = [
    {
        "start": 0.0,
        "end": 2.0,
        "text": "hello there world",
        "words": [
            {"start": 0.0, "end": 0.6, "word": "hello"},
            {"start": 0.6, "end": 1.2, "word": "there"},
            {"start": 1.2, "end": 2.0, "word": "world"},
        ],
    }
]


class FakeRunner:
    def __init__(self, items=ITEMS, language="en"):
        self.calls = 0
        self.items = items
        self.language = language

    def __call__(self, path, model, language):
        self.calls += 1
        return self.items, self.language


class TranscribeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.media = self.dir / "clip.mp4"
        self.media.write_bytes(b"not really a video" * 100)

    def tearDown(self):
        self.tmp.cleanup()

    def test_runs_and_returns_segments(self):
        runner = FakeRunner()
        segments, language, path = transcribe.transcribe(self.media, self.dir / "cache", runner=runner)
        self.assertEqual(language, "en")
        self.assertEqual(segments[0].text, "hello there world")
        self.assertEqual(len(segments[0].words), 3)
        self.assertTrue(path.exists())

    def test_second_call_uses_cache(self):
        runner = FakeRunner()
        transcribe.transcribe(self.media, self.dir / "cache", runner=runner)
        segments, language, _ = transcribe.transcribe(self.media, self.dir / "cache", runner=runner)
        self.assertEqual(runner.calls, 1)
        self.assertEqual((language, len(segments)), ("en", 1))

    def test_cache_key_depends_on_model_and_content(self):
        a = transcribe.file_key(self.media, "small")
        self.assertNotEqual(a, transcribe.file_key(self.media, "base.en"))
        other = self.dir / "other.mp4"
        other.write_bytes(b"different content here")
        self.assertNotEqual(a, transcribe.file_key(other, "small"))

    def test_corrupt_cache_is_ignored(self):
        runner = FakeRunner()
        _, _, path = transcribe.transcribe(self.media, self.dir / "cache", runner=runner)
        path.write_text("{broken", encoding="utf-8")
        with self.assertLogs("campaign_to_video.transcribe", level="WARNING"):
            transcribe.transcribe(self.media, self.dir / "cache", runner=runner)
        self.assertEqual(runner.calls, 2)

    def test_missing_media_raises(self):
        with self.assertRaises(transcribe.TranscribeError):
            transcribe.transcribe(self.dir / "missing.mp4", self.dir / "cache", runner=FakeRunner())

    def test_runner_error_propagates_and_nothing_is_cached(self):
        def failing(path, model, language):
            raise transcribe.TranscribeError("model 'x' is not in the local cache")

        with self.assertRaises(transcribe.TranscribeError):
            transcribe.transcribe(self.media, self.dir / "cache", runner=failing)
        self.assertFalse(list((self.dir / "cache").glob("transcripts/*.json")))

    def test_bad_items_are_skipped(self):
        items = ITEMS + [{"start": "x"}, {"text": "no times"}]
        with self.assertLogs("campaign_to_video.transcribe", level="WARNING"):
            segments = transcribe.to_segments(items)
        self.assertEqual(len(segments), 1)


class LanguageQATests(unittest.TestCase):
    def check(self, language, spoken=""):
        spec = CampaignSpec(english_only=True)
        info = {"width": 1080, "height": 1920, "duration": 20}
        checks = qa.run_checks(spec, VideoPlan(hook_text="Hook"), info, spoken, language)
        return {c.name: c for c in checks}["english_only"]

    def test_detected_language_wins(self):
        self.assertTrue(self.check("en").ok)
        self.assertFalse(self.check("de").ok)
        # detected language overrides the word-list guess
        self.assertTrue(self.check("en", "Promovirajte novu pjesmu kroz kreativne videe na TikToku danas svima").ok)

    def test_falls_back_to_word_list_without_language(self):
        self.assertFalse(self.check("", "Promovirajte novu pjesmu kroz kreativne videe na TikToku danas svima odmah").ok)


def _model_cached(name):
    try:
        from faster_whisper import WhisperModel

        WhisperModel(name, device="cpu", compute_type="int8", local_files_only=True)
        return True
    except Exception:  # missing package or missing model: the test is skipped
        return False


@unittest.skipUnless(shutil.which("say") and shutil.which("ffmpeg") and _model_cached("base.en"), "needs say, ffmpeg and a cached base.en model")
class RealWhisperTests(unittest.TestCase):
    def test_transcribes_spoken_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            aiff = tmp_path / "speech.aiff"
            subprocess.run(["say", "-o", str(aiff), "The biggest mistake cost five million dollars"], check=True)
            video = tmp_path / "speech.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=320x240:d=4",
                 "-i", str(aiff), "-shortest", "-c:v", "libx264", "-c:a", "aac", str(video)],
                check=True,
            )
            segments, language, _ = transcribe.transcribe(video, tmp_path / "cache", model="base.en")
            text = " ".join(s.text for s in segments).lower()
            self.assertEqual(language, "en")
            self.assertIn("mistake", text)
            self.assertTrue(any(s.words for s in segments))


if __name__ == "__main__":
    unittest.main()
