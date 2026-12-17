import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import build  # noqa: E402
from campaign_to_video.models import Segment  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


class TimingTests(unittest.TestCase):
    def test_words_without_timings_are_spread_and_shifted(self):
        segs = [Segment(10, 14, "one two three four")]
        words = build.words_from_segments(segs, 11, 13)
        self.assertEqual([w.text for w in words], ["two", "three"])
        self.assertAlmostEqual(words[0].start, 0.0)
        self.assertAlmostEqual(words[-1].end, 2.0)

    def test_words_with_timings(self):
        segs = [Segment(0, 2, "hi there", [{"start": 0.0, "end": 0.5, "word": "hi"}, {"start": 0.5, "end": 1.0, "word": "there"}])]
        words = build.words_from_segments(segs, 0, 2)
        self.assertEqual([w.text for w in words], ["hi", "there"])

    def test_caption_events_highlight_each_word(self):
        words = [build.Word(i, i + 1, f"w{i}") for i in range(3)]
        events = build.caption_events(words, chunk=3)
        self.assertEqual([e.active for e in events], [0, 1, 2])
        self.assertEqual(events[0].words, ["w0", "w1", "w2"])

    def test_a_long_line_is_split_into_equal_parts(self):
        for count, expected in ((4, [2, 2]), (5, [3, 2]), (7, [3, 2, 2]), (8, [3, 3, 2]), (3, [3]), (1, [1])):
            with self.subTest(words=count):
                events = build.caption_events([build.Word(i, i + 1, f"w{i}") for i in range(count)], chunk=3)
                sizes = []
                for e in events:
                    if e.active == 0:
                        sizes.append(len(e.words))
                self.assertEqual(sizes, expected)

    def test_a_caption_never_mixes_two_lines(self):
        words = [build.Word(0, 1, "do", 0), build.Word(1, 2, "they", 0), build.Word(2, 3, "let", 0), build.Word(3, 4, "you", 0),
                 build.Word(4, 5, "hear", 1), build.Word(5, 6, "me", 1)]
        events = build.caption_events(words, chunk=3)
        shown = {tuple(e.words) for e in events}
        self.assertEqual(shown, {("do", "they"), ("let", "you"), ("hear", "me")})

    def test_words_from_segments_remember_their_line(self):
        segs = [Segment(0, 2, "one two"), Segment(2, 4, "three four")]
        words = build.words_from_segments(segs, 0, 4)
        self.assertEqual([w.line for w in words], [0, 0, 1, 1])
        self.assertEqual([w.line for w in build.remap_words(words, [(0.0, 4.0)])], [0, 0, 1, 1])

    def test_timeline_covers_clip_and_hook(self):
        events = [build.CaptionEvent(1.0, 2.0, ["a"], 0)]
        tl = build.timeline(5.0, "Hook", events)
        self.assertAlmostEqual(tl[0][0], 0.0)
        self.assertAlmostEqual(tl[-1][1], 5.0)
        self.assertTrue(tl[0][2])  # hook visible at the start
        self.assertFalse(tl[-1][2])  # and gone by the end
        self.assertEqual(sum(1 for t in tl if t[3] == 0), 1)

    def test_ffmpeg_cmd_layouts(self):
        crop = build.ffmpeg_cmd(Path("a.mp4"), Path("o.mp4"), 2, 12, "crop")
        blur = build.ffmpeg_cmd(Path("a.mp4"), Path("o.mp4"), 2, 12, "blur")
        self.assertIn("crop=1080:1920", crop[crop.index("-filter_complex") + 1])
        self.assertIn("boxblur", blur[blur.index("-filter_complex") + 1])
        self.assertEqual(crop[crop.index("-t") + 1], "10.000")


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are required")
class IntegrationTests(unittest.TestCase):
    def test_build_video_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30:duration=6",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src),
                ],
                check=True,
            )
            segs = [Segment(0, 6, "this is a short test of the caption overlay")]
            out = tmp_path / "out" / "video.mp4"
            out.parent.mkdir()
            for layout in ("crop", "blur"):
                build.build_video(src, out, 1.0, 5.0, "Test hook text", segs, layout)
                info = build.probe(out)
                self.assertEqual((info["width"], info["height"]), (1080, 1920))
                self.assertAlmostEqual(info["duration"], 4.0, delta=0.3)


if __name__ == "__main__":
    unittest.main()
