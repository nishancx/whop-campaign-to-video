import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image  # noqa: E402

from campaign_to_video import build, qa, retention  # noqa: E402
from campaign_to_video.models import CampaignSpec, Segment, VideoPlan  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
CID = "11111111-2222-3333-4444-555555555555"


def words(*spans):
    return [{"start": s, "end": e, "word": f"w{i}"} for i, (s, e) in enumerate(spans)]


def seg(start, end, spans=None):
    return Segment(start, end, "spoken words", words(*spans) if spans else [])


class KeepIntervalTests(unittest.TestCase):
    def test_long_gap_is_cut_and_short_gap_is_kept(self):
        # speech 0-2, a 0.4s gap (kept), speech 2.4-4, a 3s gap (cut), speech 7-9
        segments = [seg(0, 9, [(0.0, 2.0), (2.4, 4.0), (7.0, 9.0)])]
        keeps = retention.keep_intervals(segments, 0.0, 10.0)
        self.assertEqual(len(keeps), 2)
        self.assertAlmostEqual(keeps[0][0], 0.0)
        self.assertGreater(keeps[0][1], 4.0)  # the breath after the word is kept
        self.assertLess(keeps[0][1], 4.5)
        self.assertLess(keeps[1][0], 7.0)
        self.assertGreater(keeps[1][0], 6.5)  # starts just before the next word
        self.assertLessEqual(keeps[1][1], 10.0)

    def test_leading_silence_is_trimmed_so_the_hook_starts_at_once(self):
        keeps = retention.keep_intervals([seg(0, 8, [(3.0, 5.0), (5.2, 8.0)])], 0.0, 10.0)
        self.assertAlmostEqual(keeps[0][0], 3.0 - retention.LEAD_IN, places=2)

    def test_trailing_silence_is_trimmed(self):
        keeps = retention.keep_intervals([seg(0, 4, [(0.0, 2.0), (2.1, 4.0)])], 0.0, 12.0)
        self.assertAlmostEqual(keeps[-1][1], 4.0 + retention.TAIL_OUT, places=2)

    def test_no_speech_means_no_cuts(self):
        self.assertEqual(retention.keep_intervals([], 0.0, 10.0), [(0.0, 10.0)])

    def test_tiny_saving_is_ignored(self):
        segments = [seg(0, 10, [(0.0, 4.9), (5.0, 9.8)])]
        self.assertEqual(retention.keep_intervals(segments, 0.0, 10.0), [(0.0, 10.0)])

    def test_minimum_length_blocks_cuts(self):
        segments = [seg(0, 9, [(0.0, 2.0), (7.0, 9.0)])]
        self.assertEqual(retention.keep_intervals(segments, 0.0, 10.0, min_total=8.0), [(0.0, 10.0)])
        self.assertEqual(len(retention.keep_intervals(segments, 0.0, 10.0, min_total=3.0)), 2)

    def test_segment_without_word_timings_uses_segment_bounds(self):
        segments = [seg(0, 2), seg(8, 10)]
        keeps = retention.keep_intervals(segments, 0.0, 10.0)
        self.assertEqual(len(keeps), 2)

    def test_window_start_is_respected(self):
        keeps = retention.keep_intervals([seg(10, 30, [(12.0, 14.0), (20.0, 22.0)])], 10.0, 30.0)
        self.assertGreaterEqual(keeps[0][0], 10.0)
        self.assertLessEqual(keeps[-1][1], 30.0)


class RemapTests(unittest.TestCase):
    def test_remap_time(self):
        keeps = [(0.0, 4.0), (7.0, 9.0)]
        self.assertEqual(retention.remap_time(1.0, keeps), 1.0)
        self.assertEqual(retention.remap_time(7.5, keeps), 4.5)
        self.assertIsNone(retention.remap_time(5.0, keeps))

    def test_remap_words_shifts_and_drops(self):
        ws = [build.Word(1.0, 1.5, "a"), build.Word(5.0, 5.5, "cut"), build.Word(7.2, 7.8, "b")]
        out = build.remap_words(ws, [(0.0, 4.0), (7.0, 9.0)])
        self.assertEqual([w.text for w in out], ["a", "b"])
        self.assertAlmostEqual(out[1].start, 4.2)
        self.assertAlmostEqual(out[1].end, 4.8)


class ZoomTests(unittest.TestCase):
    def test_schedule_is_contiguous_and_short(self):
        for duration in (5.0, 14.7, 23.5, 60.0):
            with self.subTest(duration=duration):
                steps = retention.zoom_schedule(duration)
                self.assertAlmostEqual(steps[0][0], 0.0)
                self.assertAlmostEqual(steps[-1][1], duration, places=2)
                for (_, e1, _), (s2, _, _) in zip(steps, steps[1:]):
                    self.assertAlmostEqual(e1, s2, places=3)
                self.assertLessEqual(max(e - s for s, e, _ in steps), 3.0 + 0.8)  # a folded tail may add a little

    def test_starts_unzoomed_and_alternates_with_deeper_resets(self):
        steps = retention.zoom_schedule(30.0)
        self.assertEqual(steps[0][2], 1.0)
        zoomed = [z for _, _, z in steps if z > 1.0]
        self.assertEqual(set(zoomed), set(retention.LEVELS))
        self.assertEqual(zoomed[0], retention.LEVELS[0])
        self.assertEqual(zoomed[1], retention.LEVELS[1])
        self.assertTrue(all(z == 1.0 for i, (_, _, z) in enumerate(steps) if i % 2 == 0))

    def test_no_flash_from_a_tiny_last_step(self):
        steps = retention.zoom_schedule(2.4 + 2.0 + 0.3)  # last step would be 0.3s
        self.assertTrue(all(e - s >= 0.8 for s, e, _ in steps))

    def test_expression(self):
        expr = retention.zoom_expression([(0, 2, 1.0), (2, 4, 1.1), (4, 6, 1.0)])
        self.assertEqual(expr, "if(between(t,2.000,4.000),1.100,1)")
        self.assertEqual(retention.zoom_expression([]), "1")


class PlanTests(unittest.TestCase):
    SEGMENTS = [seg(0, 9, [(0.0, 2.0), (2.4, 4.0), (7.0, 9.0)])]

    def test_auto_applies_cuts_and_zooms(self):
        plan = retention.plan_retention(CampaignSpec(), self.SEGMENTS, 0.0, 10.0)
        self.assertGreater(plan.removed_seconds, 1.0)
        self.assertEqual(len(plan.keeps), 2)
        self.assertAlmostEqual(plan.zooms[-1][1], plan.out_duration, places=2)
        self.assertTrue(any("dead air" in n for n in plan.notes))
        self.assertLessEqual(plan.to_dict()["max_unchanged_seconds"], 3.8)

    def test_footage_with_burned_text_is_left_alone(self):
        plan = retention.plan_retention(CampaignSpec(), self.SEGMENTS, 0.0, 10.0, "auto", footage_has_text=True)
        self.assertEqual((plan.keeps, plan.zooms), ([], []))
        self.assertIn("on-screen text", plan.notes[0])

    def test_modes(self):
        off = retention.plan_retention(CampaignSpec(), self.SEGMENTS, 0.0, 10.0, "off")
        self.assertEqual((off.keeps, off.zooms), ([], []))
        forced = retention.plan_retention(CampaignSpec(), self.SEGMENTS, 0.0, 10.0, "on", footage_has_text=True)
        self.assertTrue(forced.keeps and forced.zooms)

    def test_no_speech_still_gets_zooms_but_no_cuts(self):
        plan = retention.plan_retention(CampaignSpec(), [], 0.0, 20.0)
        self.assertEqual(plan.keeps, [(0.0, 20.0)])
        self.assertEqual(plan.removed_seconds, 0.0)
        self.assertGreater(len(plan.zooms), 4)

    def test_brief_minimum_length_is_kept(self):
        plan = retention.plan_retention(CampaignSpec(min_len=9.0), self.SEGMENTS, 0.0, 10.0)
        self.assertEqual(plan.keeps, [(0.0, 10.0)])


class CommandTests(unittest.TestCase):
    def cmd(self, **kw):
        return build.ffmpeg_cmd(Path("a.mp4"), Path("o.mp4"), 2.0, 12.0, "crop", None, False, None, **kw)

    def graph(self, cmd):
        return cmd[cmd.index("-filter_complex") + 1]

    def test_cuts_add_select_and_audio_select(self):
        cmd = self.cmd(keeps=[(0.0, 4.0), (7.0, 9.0)], zooms=None, has_audio_stream=True, out_length=6.0)
        graph = self.graph(cmd)
        self.assertIn("select='between(t,0.000,4.000)+between(t,7.000,9.000)'", graph)
        self.assertIn("setpts=N/(30*TB)", graph)
        self.assertIn("aselect='between(t,0.000,4.000)+between(t,7.000,9.000)'", graph)
        self.assertEqual(cmd[cmd.index("-map", cmd.index("[v]")) + 1], "[a]")
        self.assertEqual(cmd[cmd.index("-i") - 1], "10.000")  # reads the whole source window
        self.assertEqual(cmd[cmd.index("-t", cmd.index("-filter_complex")) + 1], "6.000")  # writes the cut length

    def test_no_cuts_keeps_plain_audio_map(self):
        cmd = self.cmd(keeps=None, zooms=None)
        self.assertNotIn("select=", self.graph(cmd))
        self.assertIn("0:a?", cmd)

    def test_cuts_without_an_audio_stream_skip_aselect(self):
        graph = self.graph(self.cmd(keeps=[(0.0, 2.0)], has_audio_stream=False, out_length=2.0))
        self.assertNotIn("aselect", graph)

    def test_zooms_add_per_frame_scale_then_crop(self):
        graph = self.graph(self.cmd(zooms=[(0.0, 2.0, 1.0), (2.0, 4.0, 1.1)]))
        self.assertIn("eval=frame", graph)
        self.assertIn("if(between(t,2.000,4.000),1.100,1)", graph)
        self.assertIn("crop=1080:1920,setsar=1[zoomed]", graph)

    def test_all_normal_zoom_list_adds_nothing(self):
        self.assertNotIn("eval=frame", self.graph(self.cmd(zooms=[(0.0, 5.0, 1.0)])))


def make_stripe_video(path, seconds=10):
    """Black 1080x1920 picture with a white stripe on the far right; a tone in 0-2s and 6-8s only."""
    stripe = Path(path).with_suffix(".png")
    img = Image.new("RGB", (1080, 1920), (0, 0, 0))
    img.paste((255, 255, 255), (1000, 0, 1080, 1920))
    img.save(stripe)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", "30", "-t", str(seconds), "-i", str(stripe),
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-af", "volume=0:enable='between(t,2,6)+gt(t,8)'",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )


def pixel(video, seconds, xy, workdir):
    frame = Path(workdir) / f"p_{seconds}.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(seconds), "-i", str(video), "-frames:v", "1", str(frame)], check=True)
    return Image.open(frame).convert("RGB").getpixel(xy)


def audio_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are required")
class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.src = Path(cls.tmp.name) / "stripe.mp4"
        make_stripe_video(cls.src)
        cls.segments = [seg(0, 8, [(0.2, 1.9), (6.2, 7.9)])]  # speech where the tone is

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def render(self, tmp, plan, overlays=False):
        out = Path(tmp) / "out" / "video.mp4"
        decided = build.build_video(self.src, out, 0.0, 10.0, "Hook", self.segments, "crop", overlays, None, plan)
        return out, decided

    def test_dead_air_is_removed_from_picture_and_sound(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = retention.plan_retention(CampaignSpec(), self.segments, 0.0, 10.0)
            self.assertEqual(len(plan.keeps), 2)
            out, decided = self.render(tmp, plan)
            info = build.probe(out)
            self.assertAlmostEqual(info["duration"], plan.out_duration, delta=0.25)
            self.assertLess(info["duration"], 6.0)  # the source window was 10 s
            self.assertAlmostEqual(audio_duration(out), info["duration"], delta=0.3)  # sound and picture stay in step
            self.assertEqual((info["width"], info["height"]), (1080, 1920))
            self.assertEqual(decided["retention"]["cuts"], [[round(s, 2), round(e, 2)] for s, e in plan.keeps])

    def test_zoom_punches_in_on_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = retention.plan_retention(CampaignSpec(), [], 0.0, 10.0)  # zooms only
            out, decided = self.render(tmp, plan)
            self.assertGreater(decided["retention"]["zoom_changes"], 3)  # zooms recorded in the decision
            xy = (1070, 960)  # inside the white stripe unzoomed, outside it when zoomed 1.1x
            normal = pixel(out, 1.0, xy, tmp)
            zoomed = pixel(out, 3.0, xy, tmp)
            self.assertGreater(sum(normal) / 3, 200)
            self.assertLess(sum(zoomed) / 3, 60)
            self.assertGreater(sum(pixel(out, 5.0, xy, tmp)) / 3, 200)  # back to normal in the next step

    def test_captions_follow_the_cut_timeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = retention.plan_retention(CampaignSpec(), self.segments, 0.0, 10.0)
            out, _ = self.render(tmp, plan, overlays=True)
            events = (Path(tmp) / "out" / "overlay" / "overlay.txt").read_text()
            total = sum(float(line.split()[1]) for line in events.splitlines() if line.startswith("duration"))
            self.assertAlmostEqual(total, plan.out_duration, delta=0.05)  # overlay track matches the cut length

    def test_cuts_and_zooms_off_leaves_length_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, decided = self.render(tmp, retention.plan_retention(CampaignSpec(), self.segments, 0.0, 10.0, "off"))
            self.assertIsNone(decided["retention"])
            self.assertAlmostEqual(build.probe(out)["duration"], 10.0, delta=0.2)

    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            detail = {
                "id": CID, "name": "Example Show",
                "description": "Clip the best moments from the official footage into short vertical clips for social media. Keep every clip positive, well edited and easy to follow for new viewers.",
                "configuration": {
                    "content": {"contentTypes": [{"name": "Clipping"}], "guidelines": "Caption must include #Show. Minimum 3 seconds."},
                    "referenceMaterial": [{"mediaType": "external", "url": "https://drive.google.com/drive/folders/abc"}],
                    "payoutModel": [{"platform": "tiktok", "rate": 100, "minPayout": 100, "maxPayout": 1000}],
                },
            }
            queries = [{"queryKey": ["campaigns", "detail", CID], "state": {"data": detail}}]
            flight = '0:{"state":{"queries":' + json.dumps(queries) + "}}"
            page = tmp_path / "page.html"
            page.write_text("<script>self.__next_f.push([1," + json.dumps(flight) + "])</script>", encoding="utf-8")
            transcript = tmp_path / "t.json"
            transcript.write_text(json.dumps({"segments": [
                {"start": 0.2, "end": 1.9, "text": "first part of speech", "words": words((0.2, 1.0), (1.0, 1.9))},
                {"start": 6.2, "end": 7.9, "text": "second part of speech", "words": words((6.2, 7.0), (7.0, 7.9))},
            ]}))
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))

            def run(mode):
                return subprocess.run(
                    [sys.executable, "-m", "campaign_to_video", "make-video", f"https://example.com/c/campaigns/{CID}",
                     "--html", str(page), "--footage", str(self.src), "--transcript", str(transcript),
                     "--cache", str(tmp_path / "cache"), "--out", str(tmp_path / f"out_{mode}"), "--layout", "crop",
                     "--retention", mode],
                    capture_output=True, text=True, env=env,
                )

            on = run("on")
            self.assertEqual(on.returncode, 0, on.stderr)
            plan = json.loads((tmp_path / "out_on" / CID / "plan.json").read_text())
            report = json.loads((tmp_path / "out_on" / CID / "qa.json").read_text())
            self.assertIsNotNone(plan["retention"])
            self.assertGreater(plan["retention"]["removed_seconds"], 1.0)
            self.assertIn("picture_changes_every_3s", {c["name"] for c in report["checks"]})
            self.assertTrue(report["passed"])
            off = run("off")
            plan_off = json.loads((tmp_path / "out_off" / CID / "plan.json").read_text())
            self.assertIsNone(plan_off["retention"])


class QATests(unittest.TestCase):
    INFO = {"width": 1080, "height": 1920, "duration": 20}

    def check(self, retention_info):
        plan = VideoPlan(hook_text="H", retention=retention_info)
        return {c.name: c for c in qa.run_checks(CampaignSpec(), plan, self.INFO)}.get("picture_changes_every_3s")

    def test_applied_and_fast_enough(self):
        self.assertTrue(self.check({"max_unchanged_seconds": 2.8, "zoom_changes": 8}).ok)

    def test_applied_but_too_slow_fails(self):
        self.assertFalse(self.check({"max_unchanged_seconds": 4.2, "zoom_changes": 3}).ok)

    def test_a_shot_of_exactly_three_seconds_passes_despite_rounding(self):
        self.assertTrue(self.check({"max_unchanged_seconds": 3.0004, "zoom_changes": 5}).ok)
        self.assertFalse(self.check({"max_unchanged_seconds": 3.06, "zoom_changes": 5}).ok)

    def test_not_applied_adds_no_check(self):
        self.assertIsNone(self.check(None))


if __name__ == "__main__":
    unittest.main()
