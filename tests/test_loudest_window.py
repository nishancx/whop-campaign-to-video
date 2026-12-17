import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import cli, energy, extract, plan, qa  # noqa: E402
from campaign_to_video.models import CampaignSpec, Segment, VideoPlan  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
CID = "11111111-2222-3333-4444-555555555555"


class ProfileParsingTests(unittest.TestCase):
    def test_values_and_silence(self):
        text = "lavfi.astats.Overall.RMS_level=-23.5\nlavfi.astats.Overall.RMS_level=-inf\nlavfi.astats.Overall.RMS_level=-61.0\nnoise\n"
        self.assertEqual(energy.parse_profile(text), [-23.5, -90.0, -61.0])

    def test_very_quiet_values_are_floored(self):
        self.assertEqual(energy.parse_profile("lavfi.astats.Overall.RMS_level=-120.0"), [-90.0])

    def test_nan_counts_as_silence(self):
        self.assertEqual(energy.parse_profile("lavfi.astats.Overall.RMS_level=nan"), [-90.0])

    def test_nothing_to_parse(self):
        self.assertEqual(energy.parse_profile("no levels here"), [])


class BestStartTests(unittest.TestCase):
    QUIET, LOUD = -50.0, -15.0

    def test_finds_the_loud_middle(self):
        profile = [self.QUIET] * 40 + [self.LOUD] * 30 + [self.QUIET] * 40
        start = energy.best_start(profile, 25)
        self.assertGreaterEqual(start, 40)
        self.assertLessEqual(start, 45)  # a 25 s window fits inside the 30 s loud block

    def test_a_short_loud_burst_beats_a_long_moderate_stretch(self):
        profile = [-30.0] * 60 + [-12.0] * 10 + [-50.0] * 30
        start = energy.best_start(profile, 20)
        self.assertGreaterEqual(start, 50)  # the window reaches the burst

    def test_ties_keep_the_earlier_start(self):
        self.assertEqual(energy.best_start([-20.0] * 100, 25), 0.0)

    def test_silent_clip_starts_at_zero(self):
        self.assertEqual(energy.best_start([-90.0] * 100, 25), 0.0)

    def test_short_or_empty_profiles(self):
        self.assertEqual(energy.best_start([], 25), 0.0)
        self.assertEqual(energy.best_start([-20.0] * 20, 25), 0.0)
        self.assertEqual(energy.best_start([-20.0] * 50, 0), 0.0)

    def test_window_never_runs_past_the_end(self):
        profile = [self.QUIET] * 50 + [self.LOUD] * 50  # loudest part is the very end
        start = energy.best_start(profile, 25)
        self.assertLessEqual(start + 25, len(profile))
        self.assertEqual(start, 50.0)  # the window opens as the loud block begins; later starts only tie


def spec(**kw):
    base = dict(name="Example Show", allowed_formats=["clipping"], min_len=10.0, max_len=60.0)
    base.update(kw)
    return CampaignSpec(**base)


PROFILE = [-50.0] * 80 + [-15.0] * 40 + [-50.0] * 80  # 200 s, loud from 80 to 120


class PlanTests(unittest.TestCase):
    def test_no_speech_starts_at_the_loud_part(self):
        p = plan.deterministic_plan(spec(), "official_clip", [], 200.0, loudness=PROFILE)
        self.assertGreaterEqual(p.start, 80.0)
        self.assertLessEqual(p.end, 120.0 + 1)
        self.assertAlmostEqual(p.end - p.start, 25.0, places=1)
        self.assertTrue(any("loudest" in n for n in p.notes))
        self.assertFalse(any("used the start of the file" in n for n in p.notes))

    def test_speech_decides_the_window_not_loudness(self):
        segs = [Segment(0, 20, "The biggest mistake cost five million dollars today.")]
        p = plan.deterministic_plan(spec(), "official_clip", segs, 200.0, loudness=PROFILE)
        self.assertEqual(p.start, 0.0)
        self.assertFalse(any("loudest" in n for n in p.notes))

    def test_a_short_clip_is_left_alone(self):
        p = plan.deterministic_plan(spec(), "official_clip", [], 28.0, loudness=[-50.0] * 10 + [-15.0] * 18)
        self.assertEqual(p.start, 0.0)

    def test_no_loudness_means_the_start_of_the_file(self):
        p = plan.deterministic_plan(spec(), "official_clip", [], 200.0)
        self.assertEqual(p.start, 0.0)
        self.assertTrue(any("used the start of the file" in n for n in p.notes))

    def test_brief_length_limits_are_kept(self):
        p = plan.deterministic_plan(spec(min_len=30.0, max_len=40.0), "official_clip", [], 200.0, loudness=PROFILE)
        self.assertGreaterEqual(p.end - p.start, 30.0)
        self.assertLessEqual(p.end - p.start, 40.0)

    def test_an_already_loud_start_stays_at_zero(self):
        p = plan.deterministic_plan(spec(), "official_clip", [], 200.0, loudness=[-15.0] * 200)
        self.assertEqual(p.start, 0.0)
        self.assertTrue(any("used the start of the file" in n or "loudest" not in n for n in p.notes))


class SubjectTests(unittest.TestCase):
    def test_parenthetical_subtitles_are_dropped(self):
        self.assertEqual(plan.subject_from_spec(CampaignSpec(name="Santa Santana (Leave One Light On) Clips")), "Santa Santana")
        self.assertEqual(plan.subject_from_spec(CampaignSpec(name="Beast Games")), "Beast Games")


class ArtistAndSongTests(unittest.TestCase):
    TEXT = "Identify the artist as Banana Santana and the song as Santa Santana (Leave One Light On) in the post or caption."

    def spec(self, text):
        return extract.extract_heuristic({"id": "c", "name": "n", "description": "x" * 160, "guidelines": text, "docs": {}, "payout": {}})

    def test_names_are_extracted(self):
        self.assertEqual(self.spec(self.TEXT).caption_all, ["Banana Santana", "Santa Santana (Leave One Light On)"])

    def test_variants_and_no_match(self):
        self.assertEqual(self.spec("Identify artist as Jane Doe and song as Blue Sky.").caption_all, ["Jane Doe", "Blue Sky"])
        self.assertEqual(self.spec("Say nice things about the artist.").caption_all, [])

    def test_caption_gets_a_credit_line_once(self):
        s = spec(caption_all=["Banana Santana", "Santa Santana (Leave One Light On)"])
        caption = plan.build_caption(s, "Best moment")
        self.assertEqual(caption.split("\n")[1], "Banana Santana - Santa Santana (Leave One Light On)")
        again = plan.build_caption(s, caption)  # already holds both names: nothing is added
        self.assertEqual(again.count("Banana Santana"), 1)

    def test_only_the_missing_name_is_added(self):
        s = spec(caption_all=["Banana Santana", "Blue Sky"])
        caption = plan.build_caption(s, "Listen to Banana Santana")
        self.assertIn("\nBlue Sky", caption)
        self.assertEqual(caption.count("Banana Santana"), 1)

    def test_qa_checks_every_name(self):
        s = spec(caption_all=["Banana Santana", "Blue Sky"])
        info = {"width": 1080, "height": 1920, "duration": 20}
        ok = {c.name: c for c in qa.run_checks(s, VideoPlan(hook_text="H", caption="Banana Santana - Blue Sky"), info)}
        bad = {c.name: c for c in qa.run_checks(s, VideoPlan(hook_text="H", caption="Banana Santana only"), info)}
        self.assertTrue(ok["caption_names"].ok)
        self.assertFalse(bad["caption_names"].ok)
        self.assertIn("Blue Sky", bad["caption_names"].detail)


class PlainTaskTests(unittest.TestCase):
    def test_disclose_and_direct_lines_reach_the_checklist(self):
        text = (
            "Disclose the promotional relationship as required by the platform and applicable rules.\n"
            "Direct viewers to the official site where the platform permits.\n"
            "Lead with a strong hook from the song.\n"
        )
        spec_ = extract.extract_heuristic({"id": "c", "name": "n", "description": "x" * 160, "guidelines": text, "docs": {}, "payout": {}})
        self.assertEqual(len(spec_.manual_requirements), 2)
        items = qa.manual_review(spec_)
        self.assertTrue(any(i.startswith("Do: Disclose") for i in items))
        self.assertFalse(any("strong hook" in i for i in items))


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are required")
class RealAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls.tmp.name) / "song.mp4"
        # 90 s: quiet 0-30, loud 30-60, quiet 60-90
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x303060:s=270x480:r=10:d=90",
             "-f", "lavfi", "-i", "sine=frequency=330:duration=90", "-af", "volume=0.02:enable='lt(t,30)+gt(t,60)'",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(cls.video)],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_profile_shows_the_loud_block(self):
        profile = energy.loudness_profile(self.video)
        self.assertAlmostEqual(len(profile), 90, delta=2)
        quiet = sum(profile[5:25]) / 20
        loud = sum(profile[35:55]) / 20
        self.assertGreater(loud - quiet, 20)  # 50x louder in amplitude is about 34 dB
        start = energy.best_start(profile, 25)
        self.assertGreaterEqual(start, 28)
        self.assertLessEqual(start, 36)

    def test_cli_cuts_the_clip_from_the_loud_part(self):
        detail = {
            "id": CID, "name": "Example Song Clips",
            "description": "Clip the official music video into short vertical clips for social media. Keep every clip positive and easy to follow.",
            "configuration": {
                "content": {"contentTypes": [{"name": "Clipping"}], "guidelines": "Caption must include #Song. Minimum 10 seconds."},
                "referenceMaterial": [{"mediaType": "external", "url": "https://drive.google.com/drive/folders/abc"}],
                "payoutModel": [{"platform": "tiktok", "rate": 100, "minPayout": 100, "maxPayout": 1000}],
            },
        }
        queries = [{"queryKey": ["campaigns", "detail", CID], "state": {"data": detail}}]
        flight = '0:{"state":{"queries":' + json.dumps(queries) + "}}"
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "page.html"
            page.write_text("<script>self.__next_f.push([1," + json.dumps(flight) + "])</script>", encoding="utf-8")
            argv = ["make-video", f"https://example.com/c/campaigns/{CID}", "--html", str(page), "--footage", str(self.video),
                    "--cache", str(Path(tmp) / "cache"), "--out", str(Path(tmp) / "out"), "--layout", "crop", "--retention", "off", "--reach", "off"]
            with contextlib.redirect_stdout(io.StringIO()):
                code = cli.main(argv)
            self.assertEqual(code, 0)
            plan_json = json.loads((Path(tmp) / "out" / CID / "plan.json").read_text())
        self.assertGreaterEqual(plan_json["start"], 28)
        self.assertLessEqual(plan_json["start"], 36)
        self.assertTrue(any("loudest" in n for n in plan_json["notes"]))


if __name__ == "__main__":
    unittest.main()
