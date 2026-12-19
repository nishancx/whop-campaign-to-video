import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import auto, build, episodes, extract, guidelines, plan as planner, qa  # noqa: E402
from campaign_to_video.models import CampaignSpec, VideoPlan  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))

DOC = """Post on TikTok, Instagram, and YouTube. 9:16 vertical format.
Every clip must have an onscreen title.
Use CTA in every clip including on screen
Tag the correct cast member in every clip. See the strategy doc for handles.
Each beginning of your video should start off strong with a slight build up in 3-5 secs to catch attention.
TikTok story: use the QR code provided: https://drive.google.com/file/d/QRQRQRQRQR/view?usp=drive_link
Episode: https://drive.google.com/file/d/EPEPEPEPEP/view
4. CTAs
Include one CTA in every caption. Rotate. Do not repeat the same one back to back.
Watch the show on ExampleTV
Download ExampleTV to watch the full episode
When someone comments asking where to watch, reply with the link.
5. Cast Handles
Tag the correct cast member in every clip.
Jane Doe \u2014 @janedoe
John Smith \u2014 @johnsmith
DJ Example - @djexample
6. Episode Rollout
"""


def brief(text=DOC):
    return extract.extract_heuristic({"id": "c", "name": "Example Show Clipping", "description": "Clip the show." * 10, "guidelines": "See doc", "docs": {"d": text}, "payout": {}, "content_types": ["Clipping"], "categories": []})


class ExtractionTests(unittest.TestCase):
    def test_brief_demands_are_read(self):
        s = brief()
        self.assertEqual(s.aspect, "9:16")
        self.assertTrue(s.cta_on_screen and s.title_required and s.cast_tag_required)
        self.assertEqual(s.cta_lines, ["Watch the show on ExampleTV", "Download ExampleTV to watch the full episode"])
        self.assertEqual(s.cast, {"Jane Doe": "@janedoe", "John Smith": "@johnsmith", "DJ Example": "@djexample"})

    def test_a_build_up_time_is_not_a_clip_length(self):
        s = brief()
        self.assertEqual((s.min_len, s.max_len), (None, None))
        self.assertEqual(brief("Clips must be 15-30 seconds long.").min_len, 15.0)

    def test_a_qr_code_link_is_not_footage(self):
        links = brief().footage_links
        self.assertTrue(any("EPEPEPEPEP" in u for u in links))
        self.assertFalse(any("QRQRQRQRQR" in u for u in links))

    def test_a_plain_brief_asks_for_none_of_this(self):
        s = brief("Post clips of the show. Be kind.")
        self.assertEqual((s.aspect, s.cta_lines, s.cast, s.cta_on_screen, s.cast_tag_required), ("", [], {}, False, False))


class OverrideTests(unittest.TestCase):
    def test_a_9_16_brief_beats_the_native_house_rule(self):
        rules = guidelines.resolve(brief(), "official_clip", False)
        self.assertEqual(rules.layout["shape"], "crop")
        self.assertEqual(planner.decide_layout(rules, 1920, 1080), ("crop", (1080, 1920)))
        self.assertTrue(any("brief beats the house rule" in line for line in rules.applied))
        self.assertFalse(any("16:9 stays 16:9" in line for line in rules.applied))
        self.assertEqual(guidelines.resolve(brief("No shape rule."), "official_clip", False).layout["shape"], "native")

    def test_cast_is_found_by_part_of_the_name_or_the_handle(self):
        s = brief()
        self.assertEqual(planner.pick_cast(s, "jane"), ("Jane Doe", "@janedoe"))
        self.assertEqual(planner.pick_cast(s, "@djexample"), ("DJ Example", "@djexample"))
        self.assertEqual(planner.pick_cast(s, ""), ("", ""))
        for bad in ("nobody", "j"):
            with self.assertRaises(ValueError):
                planner.pick_cast(s, bad)

    def plan(self, **kw):
        s = brief()
        p = VideoPlan(hook_text="you will not believe this", caption_body="A moment", caption="A moment")
        planner.apply_brief_extras(p, s, **kw)
        return s, p

    def test_the_name_goes_first_the_handle_is_tagged_and_the_cta_is_added(self):
        _, p = self.plan(cast="jane", cta_index=1)
        self.assertEqual(p.hook_text, "Jane Doe: you will not believe this")
        self.assertEqual(p.cta, "Download ExampleTV to watch the full episode")
        self.assertIn("@janedoe", p.caption)
        self.assertIn("Download ExampleTV", p.caption)

    def test_calls_to_action_rotate_and_your_title_wins(self):
        _, a = self.plan(cta_index=0)
        _, b = self.plan(cta_index=2, title="My own title")
        self.assertEqual(a.cta, b.cta)  # two lines, so index 2 is the first again
        self.assertEqual(b.hook_text, "My own title")

    def test_checks_fail_without_a_cast_member_and_pass_with_one(self):
        info = {"width": 1080, "height": 1920, "duration": 20}
        s, p = self.plan()
        p.layout = "crop"
        checks = {c.name: c for c in qa.run_checks(s, p, info)}
        self.assertFalse(checks["cast_member_tagged"].ok)
        self.assertIn("--cast", checks["cast_member_tagged"].detail)
        self.assertTrue(checks["cta_in_caption"].ok and checks["cta_on_screen"].ok)
        s, p = self.plan(cast="John")
        self.assertTrue({c.name: c for c in qa.run_checks(s, p, info)}["cast_member_tagged"].ok)

    def test_the_cta_is_drawn_inside_the_picture(self):
        frame = build.render_frame(None, None, (1080, 1920), "Watch the show on ExampleTV")
        box = frame.getbbox()
        self.assertIsNotNone(box)
        self.assertGreater(box[1], 1400)
        self.assertLess(box[3], 1920)
        self.assertIsNone(build.render_frame(None, None, (1080, 1920)).getbbox())


class ReachTagTests(unittest.TestCase):
    def test_a_show_with_house_in_its_name_gets_no_home_design_tags(self):
        from campaign_to_video import reach

        tags = reach.build_reach_plan(CampaignSpec(name="Stream House LA Clipping", description="Clip the show"), "Stream House LA")["hashtags"]["extra"]
        self.assertNotIn("#homedesign", tags)
        home = reach.build_reach_plan(CampaignSpec(name="Tiny home tour clips", description="house tour"), "tiny home")["hashtags"]["extra"]
        self.assertIn("#homedesign", home)


class EpisodeTests(unittest.TestCase):
    def test_loudest_windows_do_not_overlap_and_come_in_time_order(self):
        loudness = [-40.0] * 600
        for start in (100, 300, 450):
            loudness[start:start + 30] = [-5.0] * 30
        self.assertEqual(episodes.loudest_windows(loudness, 3), [100.0, 300.0, 450.0])
        picks = episodes.loudest_windows(loudness, 6)
        self.assertTrue(all(b - a >= 30 for a, b in zip(picks, picks[1:])))

    def test_the_ends_are_skipped_and_short_sound_gives_nothing(self):
        loudness = [0.0] * 5 + [-30.0] * 590 + [0.0] * 5
        self.assertTrue(all(18 <= s <= 552 for s in episodes.loudest_windows(loudness, 4)))
        self.assertEqual(episodes.loudest_windows([-10.0] * 10, 2), [])

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
    def test_moments_are_cut_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "ep.mp4"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=5:duration=100", "-f", "lavfi", "-i", "sine=duration=100",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src)], check=True)
            loud = [-30.0] * 40 + [-5.0] * 10 + [-30.0] * 50
            made = episodes.cut_moments(src, tmp / "m", 2, 10.0, measure=lambda p: loud)
            self.assertEqual(len(made), 2)
            self.assertAlmostEqual(build.probe(made[0])["duration"], 10.0, delta=0.4)
            stamp = made[0].stat().st_mtime_ns
            episodes.cut_moments(src, tmp / "m", 2, 10.0, measure=lambda p: loud)
            self.assertEqual(made[0].stat().st_mtime_ns, stamp)

    def test_a_sound_that_cannot_be_read_is_an_error(self):
        def broken(p):
            raise OSError("no sound")

        with self.assertRaises(episodes.EpisodeError):
            episodes.cut_moments(Path("x.mp4"), Path("o"), 2, measure=broken)

    def test_only_episodes_over_the_clip_limit_are_cut(self):
        from campaign_to_video.pick import Clip

        short, long_one = Clip(Path("a.mp4"), 60, 1920, 1080, True, 1), Clip(Path("ep.mp4"), 2700, 1920, 1080, True, 2)
        args = mock.Mock(count=1)
        with mock.patch.object(auto.episodes, "cut_moments") as cut, mock.patch.object(auto.pick, "scan_clips", return_value=[short]):
            self.assertEqual(auto._cut_long_episodes(args, Path("f"), [short]), [short])
            cut.assert_not_called()
            auto._cut_long_episodes(args, Path("f"), [short, long_one])
        cut.assert_called_once_with(Path("ep.mp4"), Path("f") / "moments", 4)


if __name__ == "__main__":
    unittest.main()
