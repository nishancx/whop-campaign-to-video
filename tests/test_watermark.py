import argparse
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

from campaign_to_video import build, cli, extract, qa  # noqa: E402
from campaign_to_video.build import BuildError, Watermark  # noqa: E402
from campaign_to_video.models import CampaignSpec, Segment, VideoPlan  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
CID = "11111111-2222-3333-4444-555555555555"


def spec_from(text, **kw):
    raw = {"id": CID, "name": "Example", "description": "", "guidelines": text, "docs": {}, "payout": {}}
    raw.update(kw)
    return extract.extract_heuristic(raw)


class WatermarkRuleTests(unittest.TestCase):
    def test_cnpl_rule(self):
        spec = spec_from(
            "5. The CNPL icon watermark (cnpl_icon.png in the asset pack) must be visible for the entire clip, "
            "bottom corner, never covering the ball."
        )
        self.assertTrue(spec.watermark_required)
        self.assertEqual(spec.watermark_file, "cnpl_icon.png")
        self.assertEqual(spec.watermark_position, "bottom-left")

    def test_named_corner(self):
        self.assertEqual(spec_from("The watermark must stay in the top right corner.").watermark_position, "top-right")
        self.assertEqual(spec_from("The watermark must be visible, upper left.").watermark_position, "top-left")
        self.assertEqual(spec_from("The watermark must be visible all clip.").watermark_position, "")

    def test_logo_phrases(self):
        self.assertTrue(spec_from("Every clip must be with logo.").watermark_required)
        self.assertTrue(spec_from("Show the brand logo on screen at all times").watermark_required)

    def test_structured_logo_flag(self):
        self.assertTrue(spec_from("nothing about logos", logo_required=True).watermark_required)
        self.assertFalse(spec_from("nothing about logos").watermark_required)

    def test_logo_inside_the_footage_is_not_a_watermark_rule(self):
        self.assertFalse(spec_from("keep the eFlow logo on David's pullover visible").watermark_required)
        self.assertFalse(spec_from("End with the ForgeGUI logo on screen for 3+ seconds").watermark_required)

    def test_structured_flag_reaches_spec_from_page_data(self):
        from campaign_to_video import ingest

        detail = {"id": CID, "name": "x", "configuration": {"rules": {"branding": {"logoRequired": True}}}}
        self.assertTrue(ingest.normalise_campaign(detail)["logo_required"])


class PlacementTests(unittest.TestCase):
    def test_positions(self):
        self.assertEqual(build.watermark_xy("bottom-left"), ("48", "H-h-280"))
        self.assertEqual(build.watermark_xy("top-right"), ("W-w-48", "160"))
        with self.assertRaises(BuildError):
            build.watermark_xy("middle")

    def test_command_input_order(self):
        wm = Watermark(Path("logo.png"), "bottom-right", 0.2, 0.8)
        with_ov = build.ffmpeg_cmd(Path("a.mp4"), Path("o.mp4"), 0, 5, "crop", None, True, wm)
        graph = with_ov[with_ov.index("-filter_complex") + 1]
        self.assertIn("[2:v]scale=216:-1", graph)  # input 2: source, overlay list, then the logo
        self.assertIn("aa=0.80", graph)
        self.assertIn("overlay=W-w-48:H-h-280", graph)
        self.assertLess(graph.index("[comp]"), graph.index("[marked]"))  # logo goes on top of captions
        without_ov = build.ffmpeg_cmd(Path("a.mp4"), Path("o.mp4"), 0, 5, "crop", None, False, wm)
        self.assertIn("[1:v]scale=216:-1", without_ov[without_ov.index("-filter_complex") + 1])
        self.assertNotIn("-loop", build.ffmpeg_cmd(Path("a.mp4"), Path("o.mp4"), 0, 5, "crop", None, False, None))


def make_logo(path, color=(255, 0, 255, 255)):
    Image.new("RGBA", (200, 100), color).save(path)


def frame_pixel(video, seconds, xy, workdir):
    frame = Path(workdir) / f"f_{seconds}.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(seconds), "-i", str(video), "-frames:v", "1", str(frame)], check=True)
    return Image.open(frame).convert("RGB").getpixel(xy)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are required")
class WatermarkRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.src = base / "gray.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x303030:s=1080x1920:r=30:d=6",
             "-f", "lavfi", "-i", "sine=frequency=300:duration=6", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(cls.src)],
            check=True,
        )
        cls.logo = base / "logo.png"
        make_logo(cls.logo)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def build(self, out_dir, position="bottom-left", opacity=1.0, overlays=False, hook="", watermark=True):
        out = Path(out_dir) / "video.mp4"
        wm = Watermark(self.logo, position, 0.14, opacity) if watermark else None
        decided = build.build_video(self.src, out, 0.0, 5.0, hook, [Segment(0, 5, "some spoken words here")], "crop", overlays, wm)
        return out, decided

    def is_magenta(self, rgb):
        r, g, b = rgb
        return r > 200 and g < 70 and b > 200

    def test_logo_visible_at_start_middle_and_end_in_each_corner(self):
        # logo is 151x75 px after scaling; the centre of each corner box:
        centres = {
            "bottom-left": (48 + 75, 1920 - 280 - 37),
            "bottom-right": (1080 - 48 - 75, 1920 - 280 - 37),
            "top-left": (48 + 75, 160 + 37),
            "top-right": (1080 - 48 - 75, 160 + 37),
        }
        for position, xy in centres.items():
            with self.subTest(position=position), tempfile.TemporaryDirectory() as tmp:
                out, decided = self.build(tmp, position)
                self.assertEqual(decided["watermark"]["position"], position)
                for t in (0.1, 2.5, 4.8):
                    self.assertTrue(self.is_magenta(frame_pixel(out, t, xy, tmp)), f"{position} at {t}s")

    def test_no_logo_without_watermark(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, decided = self.build(tmp, watermark=False)
            self.assertIsNone(decided["watermark"])
            self.assertFalse(self.is_magenta(frame_pixel(out, 2.5, (123, 1603), tmp)))

    def test_opacity_blends_with_the_picture(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, _ = self.build(tmp, opacity=0.5)
            r, g, b = frame_pixel(out, 2.5, (123, 1603), tmp)
            self.assertTrue(100 < r < 200 and g < 120, (r, g, b))  # between gray (48) and magenta (255)

    def test_logo_stays_on_top_of_captions_and_hook(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, _ = self.build(tmp, overlays=True, hook="Hook text")
            self.assertTrue(self.is_magenta(frame_pixel(out, 1.0, (123, 1603), tmp)))
            self.assertTrue(self.is_magenta(frame_pixel(out, 4.5, (123, 1603), tmp)))
            self.assertEqual(build.probe(out)["height"], 1920)

    def test_missing_logo_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(BuildError):
                build.build_video(self.src, Path(tmp) / "v.mp4", 0, 3, "", [], "crop", False, Watermark(Path(tmp) / "nope.png"))

    def test_cli_end_to_end_applies_logo_and_clears_manual_item(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            guidelines = "5. The CNPL icon watermark (cnpl_icon.png in the asset pack) must be visible for the entire clip, bottom corner."
            detail = {
                "id": CID, "name": "Example", "description": "Clip the best moments from the official match footage into short vertical clips for social media.",
                "configuration": {
                    "content": {"contentTypes": [{"name": "Clipping"}], "guidelines": guidelines},
                    "referenceMaterial": [{"mediaType": "external", "url": "https://drive.google.com/drive/folders/abc"}],
                    "payoutModel": [{"platform": "tiktok", "rate": 100, "minPayout": 100, "maxPayout": 1000}],
                },
            }
            queries = [{"queryKey": ["campaigns", "detail", CID], "state": {"data": detail}}]
            flight = '0:{"state":{"queries":' + json.dumps(queries) + "}}"
            page = tmp_path / "page.html"
            page.write_text("<script>self.__next_f.push([1," + json.dumps(flight) + "])</script>", encoding="utf-8")
            src_dir = Path(__file__).resolve().parents[1] / "src"
            env = dict(os.environ, PYTHONPATH=str(src_dir))

            def run(*extra):
                return subprocess.run(
                    [sys.executable, "-m", "campaign_to_video", "make-video", f"https://example.com/c/campaigns/{CID}",
                     "--html", str(page), "--footage", str(self.src), "--cache", str(tmp_path / "cache"),
                     "--out", str(tmp_path / "out"), "--layout", "crop", *extra],
                    capture_output=True, text=True, env=env,
                )

            missing = run()
            report = json.loads((tmp_path / "out" / CID / "qa.json").read_text())
            self.assertEqual(missing.returncode, 1)  # QA failed: logo required but not supplied
            self.assertIn("watermark", {c["name"] for c in report["checks"] if not c["ok"]})
            self.assertIn("--watermark", missing.stderr)

            done = run("--watermark", str(self.logo))
            self.assertEqual(done.returncode, 0, done.stderr)
            report = json.loads((tmp_path / "out" / CID / "qa.json").read_text())
            plan = json.loads((tmp_path / "out" / CID / "plan.json").read_text())
            self.assertTrue(report["passed"])
            self.assertEqual(plan["watermark"]["file"], "logo.png")
            self.assertEqual(plan["watermark"]["position"], "bottom-left")  # from the brief's "bottom corner"
            self.assertFalse(any("watermark" in m.lower() for m in report["manual_review"] if m.startswith("Do:")))
            video = tmp_path / "out" / CID / "video.mp4"
            self.assertTrue(self.is_magenta(frame_pixel(video, 2.0, (123, 1603), tmp)))


class QATests(unittest.TestCase):
    INFO = {"width": 1080, "height": 1920, "duration": 20}

    def test_required_without_logo_fails_with_hint(self):
        spec = CampaignSpec(watermark_required=True, watermark_file="cnpl_icon.png")
        checks = {c.name: c for c in qa.run_checks(spec, VideoPlan(hook_text="H"), self.INFO)}
        self.assertFalse(checks["watermark"].ok)
        self.assertIn("cnpl_icon.png", checks["watermark"].detail)

    def test_required_with_logo_passes(self):
        spec = CampaignSpec(watermark_required=True)
        plan = VideoPlan(hook_text="H", watermark={"file": "x.png", "position": "bottom-left"})
        self.assertTrue({c.name: c for c in qa.run_checks(spec, plan, self.INFO)}["watermark"].ok)

    def test_not_required_adds_no_check(self):
        names = {c.name for c in qa.run_checks(CampaignSpec(), VideoPlan(hook_text="H"), self.INFO)}
        self.assertNotIn("watermark", names)

    def test_manual_review_drops_applied_watermark_item(self):
        spec = CampaignSpec(watermark_required=True, manual_requirements=["The watermark must be visible"])
        self.assertTrue(any("watermark" in i for i in qa.manual_review(spec, False)))
        applied = qa.manual_review(spec, True)
        self.assertFalse(any(i.startswith("Do: ") and "watermark" in i for i in applied))
        self.assertTrue(any("clear of the action" in i for i in applied))


class CliHelperTests(unittest.TestCase):
    def args(self, tmp, **kw):
        base = dict(watermark=None, watermark_position="auto", watermark_scale=0.14, watermark_opacity=1.0, cache=Path(tmp) / "cache")
        base.update(kw)
        return argparse.Namespace(**base)

    def test_no_logo_and_none_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(cli.make_watermark(self.args(tmp), CampaignSpec(campaign_id="c")))

    def test_finds_named_asset_in_the_footage_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "cache" / "footage" / "c" / "nested"
            folder.mkdir(parents=True)
            make_logo(folder / "cnpl_icon.png")
            spec = CampaignSpec(campaign_id="c", watermark_required=True, watermark_file="cnpl_icon.png", watermark_position="top-right")
            wm = cli.make_watermark(self.args(tmp), spec)
            self.assertEqual((wm.path.name, wm.position), ("cnpl_icon.png", "top-right"))

    def test_explicit_position_beats_the_brief(self):
        with tempfile.TemporaryDirectory() as tmp:
            logo = Path(tmp) / "l.png"
            make_logo(logo)
            spec = CampaignSpec(campaign_id="c", watermark_position="top-right")
            wm = cli.make_watermark(self.args(tmp, watermark=logo, watermark_position="bottom-right"), spec)
            self.assertEqual(wm.position, "bottom-right")
            self.assertEqual(cli.make_watermark(self.args(tmp, watermark=logo), CampaignSpec(campaign_id="c")).position, "bottom-left")

    def test_bad_settings_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            logo = Path(tmp) / "l.png"
            make_logo(logo)
            spec = CampaignSpec(campaign_id="c")
            for kw in ({"watermark_scale": 0.9}, {"watermark_opacity": 0.0}):
                with self.assertRaises(ValueError):
                    cli.make_watermark(self.args(tmp, watermark=logo, **kw), spec)
            bad = Path(tmp) / "bad.png"
            bad.write_text("not an image")
            with self.assertRaises(ValueError):
                cli.make_watermark(self.args(tmp, watermark=bad), spec)


if __name__ == "__main__":
    unittest.main()
