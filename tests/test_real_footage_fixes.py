import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image  # noqa: E402

from campaign_to_video import build, extract, ingest, plan, qa, transcribe  # noqa: E402
from campaign_to_video.models import CampaignSpec, Segment, VideoPlan  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def seg(start, end, text="words here", nsp=0.0, lp=-0.3):
    return Segment(start, end, text, [], nsp, lp)


class SpeechFilterTests(unittest.TestCase):
    def test_clear_speech_is_kept(self):
        kept, reason = transcribe.clean_speech([seg(0, 6), seg(6, 14)], 20.0)
        self.assertEqual(len(kept), 2)
        self.assertEqual(reason, "")

    def test_music_like_segments_are_dropped(self):
        kept, reason = transcribe.clean_speech([seg(0, 6), seg(6, 14, lp=-1.6), seg(14, 18, nsp=0.9)], 20.0)
        self.assertEqual(len(kept), 1)
        self.assertIn("2 low-confidence", reason)

    def test_all_music_gives_no_speech(self):
        kept, reason = transcribe.clean_speech([seg(0, 5, lp=-1.8), seg(5, 9, nsp=0.8)], 20.0)
        self.assertEqual(kept, [])
        self.assertIn("music", reason)

    def test_sparse_speech_over_long_clip_is_treated_as_music(self):
        # the real case: 2.9 s of "speech" (song lyrics) in a 23.5 s clip
        kept, reason = transcribe.clean_speech([seg(0, 1.8), seg(2.0, 2.9)], 23.5)
        self.assertEqual(kept, [])
        self.assertIn("treated as music", reason)

    def test_empty_transcript(self):
        self.assertEqual(transcribe.clean_speech([], 20.0), ([], "no speech found"))

    def test_quality_fields_survive_to_segments(self):
        items = [{"start": 0, "end": 2, "text": "hi", "no_speech_prob": 0.7, "avg_logprob": -1.2}]
        s = transcribe.to_segments(items)[0]
        self.assertEqual((s.no_speech_prob, s.avg_logprob), (0.7, -1.2))


COUNTDOWN_TEXT = (
    "Clip official footage from the Clipping folder (Dropbox - \"Clips with Text\")\n"
    "CAPTION MUST tag @countdownnye in a fun, natural way - e.g. \"oh we will so be there @countdownnye\"\n"
    "Optional Caption: oh we will so be there @countdownnye, Must include @countdownnye\n"
)


def spec_from(text, **kw):
    raw = {"id": "c", "name": "Countdown NYE", "description": "", "guidelines": text, "docs": {}, "payout": {}, "mentions": ["countdownnye"]}
    raw.update(kw)
    return extract.extract_heuristic(raw)


class BurnedTextTests(unittest.TestCase):
    def test_brief_flags_text_clips(self):
        spec = spec_from(COUNTDOWN_TEXT)
        self.assertTrue(spec.footage_has_text)
        self.assertFalse(spec_from("Clip the show").footage_has_text)

    def test_caption_examples_are_clean(self):
        spec = spec_from(COUNTDOWN_TEXT)
        self.assertIn("oh we will so be there @countdownnye", spec.caption_examples)
        self.assertFalse(any("Must include" in e for e in spec.caption_examples))
        self.assertEqual(plan.example_caption(spec), "oh we will so be there")

    def test_file_name_can_signal_text(self):
        spec = CampaignSpec()
        self.assertTrue(plan.has_burned_text(spec, Path("Shaq - Text.mov")))
        self.assertTrue(plan.has_burned_text(spec, Path("James_Hype-Text.mov")))
        self.assertFalse(plan.has_burned_text(spec, Path("context.mov")))
        self.assertFalse(plan.has_burned_text(spec, Path("clip.mov")))

    def test_overlay_modes(self):
        text_spec = CampaignSpec(footage_has_text=True)
        self.assertFalse(plan.use_overlays(text_spec, None, "auto"))
        self.assertTrue(plan.use_overlays(text_spec, None, "on"))
        self.assertFalse(plan.use_overlays(CampaignSpec(), None, "off"))
        self.assertTrue(plan.use_overlays(CampaignSpec(), None, "auto"))

    def test_text_footage_plan_has_no_overlays_and_uses_example_caption(self):
        spec = spec_from(COUNTDOWN_TEXT)
        p = plan.deterministic_plan(spec, "official_clip", [], 23.5)
        self.assertFalse(p.overlays)
        self.assertEqual(p.hook_text, "")
        self.assertEqual(p.caption.split("\n")[0], "oh we will so be there")
        self.assertIn("@countdownnye", p.caption)
        self.assertEqual(p.caption.count("@countdownnye"), 1)  # not duplicated from the example
        self.assertTrue(any("on-screen text" in n for n in p.notes))

    def test_plain_footage_without_speech_still_gets_a_hook(self):
        spec = spec_from("Clip the show. e.g. \"what a night for the show\"")
        p = plan.deterministic_plan(spec, "official_clip", [], 20.0)
        self.assertTrue(p.overlays)
        self.assertEqual(p.hook_text, "what a night for the show")
        self.assertTrue(any("hook comes from the brief's example caption" in n for n in p.notes))

    def test_speech_hook_wins_when_present(self):
        spec = spec_from(COUNTDOWN_TEXT)
        segs = [Segment(0, 20, "The biggest moment of the night happened right here.")]
        p = plan.deterministic_plan(spec, "official_clip", segs, 20.0, Path("clip.mov"), overlays="on")
        self.assertTrue(p.hook_text.startswith("The biggest moment"))

    def test_qa_hook_check_with_overlays_off(self):
        spec = CampaignSpec()
        p = VideoPlan(overlays=False, hook_text="")
        checks = {c.name: c for c in qa.run_checks(spec, p, {"width": 1080, "height": 1920, "duration": 20})}
        self.assertTrue(checks["hook_text_in_first_3s"].ok)
        self.assertIn("not verified", checks["hook_text_in_first_3s"].detail)
        p2 = VideoPlan(overlays=True, hook_text="")
        checks = {c.name: c for c in qa.run_checks(spec, p2, {"width": 1080, "height": 1920, "duration": 20})}
        self.assertFalse(checks["hook_text_in_first_3s"].ok)


class BriefParsingTests(unittest.TestCase):
    def spec(self, text):
        return spec_from(text)

    def test_hook_timing_is_not_a_video_length(self):
        spec = self.spec("Strong Hook (First 1-3 Seconds)\nClips must be 8-60s long.")
        self.assertEqual((spec.min_len, spec.max_len), (8.0, 60.0))
        self.assertEqual(self.spec("Hook in the first 1-3 seconds").min_len, None)

    def test_numbers_are_not_hashtags(self):
        spec = self.spec("Additional Content #1 and #2\nCaption must include #RealTag")
        self.assertEqual(spec.required_hashtags, ["#RealTag"])

    def test_recommended_hashtag_block_is_optional(self):
        text = "Hashtags\nUse relevant hashtags only.\nRecommended Hashtags\n#Mindset\n#Business\n#Success\nAvoid spam hashtags.\nCaption must include #Required"
        self.assertEqual(self.spec(text).required_hashtags, ["#Required"])

    def test_use_these_hashtags_stay_required(self):
        spec = self.spec("Hashtags\nUse these: #fantasygame #coopgame\nUse the campaign hashtags.")
        self.assertEqual(spec.required_hashtags, ["#fantasygame", "#coopgame"])

    def test_numbered_rules_split_into_avoid_and_do(self):
        text = (
            "5. The icon watermark (logo.png) must be visible for the entire clip, never covering the ball.\n"
            "7. Post from an established account at least 30 days old.\n"
            "10. No AI voiceovers, AI-generated players, or AI-generated footage.\n"
            "14. Read the Clipper Guide PDF before your first post.\n"
            "3. Reposting another clipper's edit is an immediate rejection.\n"
            "6. Tag the official account in the caption: @official on TikTok.\n"
            'send this to the friend who always asks "what do we play"\n'
        )
        spec = self.spec(text)
        self.assertTrue(any("watermark" in m for m in spec.manual_requirements))
        self.assertTrue(any("30 days" in m for m in spec.manual_requirements))
        self.assertTrue(any("Clipper Guide" in m for m in spec.manual_requirements))
        self.assertTrue(any("AI voiceovers" in r for r in spec.rejection_rules))
        self.assertTrue(any("Reposting" in r for r in spec.rejection_rules))
        self.assertFalse(any("@official" in m for m in spec.manual_requirements))  # handled elsewhere
        self.assertFalse(any("friend" in m for m in spec.manual_requirements))  # quoted example text
        self.assertTrue(spec.no_ai_voice)

    def test_campaign_sound_wording(self):
        self.assertTrue(self.spec("Use one of the campaign sounds from this doc.").sound_required)
        self.assertFalse(self.spec("No official audio to tag.").sound_required)

    def test_ai_voice_in_a_not_allowed_list(self):
        self.assertTrue(self.spec("You won't be paid if:\nAI voice, AI narration or a cloned voice.").no_ai_voice)

    def test_black_bar_ban_detected(self):
        self.assertTrue(self.spec("No horizontal footage with black bars. Crop or re-frame.").no_black_bars)
        self.assertFalse(self.spec("Nice clip").no_black_bars)

    def test_manual_review_lists_do_items(self):
        spec = self.spec("5. The watermark must be visible for the entire clip.")
        self.assertTrue(any(i.startswith("Do: ") and "watermark" in i for i in qa.manual_review(spec)))


class HookFallbackTests(unittest.TestCase):
    def named(self, name, **kw):
        return CampaignSpec(name=name, **kw)

    def test_subject_is_a_short_label_not_the_campaign_title(self):
        cases = {
            "Clip Pro Pickleball: CNPL Rallies & Highlights": "CNPL",
            "Beast Games": "Beast Games",
            "The Weeknd x GTA VI": "The Weeknd",
            "Countdown NYE '26 | Repository Edits + Reposts": "Countdown NYE '26",
            "Jason Wojo Clipping | Coach & Mentor | Viral Clips": "Jason Wojo",
            "StoneWards Clipping": "StoneWards",
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(plan.subject_from_spec(self.named(name)), expected)

    def test_brand_keyword_wins(self):
        self.assertEqual(plan.subject_from_spec(self.named("Anything", caption_keywords=["Boxabl", "Casita"])), "Boxabl")

    def test_templates_follow_the_niche(self):
        sports = plan.descriptive_hooks(self.named("Clip Pro Pickleball: CNPL Rallies & Highlights"))
        self.assertEqual(sports[0], "CNPL highlight worth watching")
        music = plan.descriptive_hooks(self.named("Ordley Song Edits", sound_required=True))
        self.assertTrue(music[0].startswith("Ordley"))
        self.assertEqual(plan.descriptive_hooks(self.named("Beast Games"))[0], "Best moment from Beast Games")
        self.assertEqual(plan.descriptive_hooks(self.named("")), ["Watch this", "Best moment", "Don't skip this"])

    def test_hooks_never_promise_more_than_the_clip_shows(self):
        banned = ("you won't believe", "wait for it", "shocking", "insane")
        for name in ("Beast Games", "CNPL: Rallies", "The Weeknd x GTA VI", ""):
            for hook in plan.descriptive_hooks(self.named(name)):
                self.assertFalse(any(b in hook.lower() for b in banned), hook)

    def test_plan_without_speech_uses_template_not_campaign_title(self):
        spec = CampaignSpec(name="Clip Pro Pickleball: CNPL Rallies & Highlights", allowed_formats=["clipping"])
        p = plan.deterministic_plan(spec, "official_clip", [], 23.5)
        self.assertEqual(p.hook_text, "CNPL highlight worth watching")
        self.assertNotIn("Clip Pro Pickleball", p.hook_text)
        self.assertTrue(any("descriptive template" in n for n in p.notes))
        self.assertGreaterEqual(len(p.hook_variants), 3)
        self.assertEqual(p.hook_variants[0], p.hook_text)

    def test_variants_include_brief_examples_but_default_stays_honest(self):
        spec = CampaignSpec(name="Beast Games", hook_examples=["Nobody talks about this anymore", "The moment he realized"])
        p = plan.deterministic_plan(spec, "official_clip", [], 20.0)
        self.assertEqual(p.hook_text, "Best moment from Beast Games")
        self.assertIn("The moment he realized", p.hook_variants)
        self.assertEqual(len(p.hook_variants), len({v.lower() for v in p.hook_variants}))

    def test_speech_and_short_example_caption_still_win(self):
        spec = CampaignSpec(name="Beast Games", caption_examples=["what a night for the show"])
        self.assertEqual(plan.deterministic_plan(spec, "official_clip", [], 20.0).hook_text, "what a night for the show")
        segs = [Segment(0, 20, "The biggest moment of the night happened here.")]
        self.assertTrue(plan.deterministic_plan(spec, "official_clip", segs, 20.0).hook_text.startswith("The biggest"))

    def test_long_example_caption_is_not_used_as_a_hook(self):
        spec = CampaignSpec(name="Beast Games", caption_examples=["he almost lost it all on the very last second of the game"])
        self.assertEqual(plan.deterministic_plan(spec, "official_clip", [], 20.0).hook_text, "Best moment from Beast Games")

    def test_overlays_off_still_draws_no_hook(self):
        spec = CampaignSpec(name="Beast Games", footage_has_text=True)
        p = plan.deterministic_plan(spec, "official_clip", [], 20.0)
        self.assertEqual((p.overlays, p.hook_text, p.hook_variants), (False, "", []))


class HookExampleExtractionTests(unittest.TestCase):
    def test_quotes_near_a_hook_heading(self):
        text = (
            "Hooks & Captions You Can Use\n"
            "\u201cI gave Revana one photo of my room. Watch the window.\u201d\n"
            "\u201cWhich city should I turn into a floating island next?\u201d\n"
            "Strong Hook (First 1\u20133 Seconds)\nExamples:\n\u201cNobody talks about this\u2026\u201d\n"
            "Unrelated line with \u201cthis quote is far from any hook line at all here\u201d\n"
        )
        spec = spec_from(text)
        self.assertIn("Which city should I turn into a floating island next?", spec.hook_examples)
        self.assertIn("Nobody talks about this\u2026", spec.hook_examples)

    def test_quotes_with_handles_or_hashtags_are_skipped(self):
        spec = spec_from('Hook ideas:\n"oh we will so be there @brand"\n"tag a friend #nye party now"')
        self.assertEqual(spec.hook_examples, [])

    def test_quotes_under_an_example_on_screen_text_heading(self):
        text = (
            "Add on-screen text reacting to how well she sings.\n"
            "Example On-Screen Text / Captions:\n"
            "\"Wait, why does she sound so good?\"\n"
            "\"Her voice is actually unreal.\"\n"
            "\"Can we talk about how well she sings?\"\n"
        )
        spec = spec_from(text)
        self.assertEqual(spec.hook_examples[:2], ["Wait, why does she sound so good?", "Her voice is actually unreal."])
        self.assertEqual(spec.caption_examples[:3], spec.hook_examples[:3])

    def test_quotes_far_below_an_example_heading_are_ignored(self):
        text = "Example captions:\n" + "\n".join(f"filler line {i}" for i in range(10)) + "\n\"a quote that sits far below the heading\"\n"
        self.assertEqual(spec_from(text).hook_examples, [])

    def test_example_text_with_handles_is_skipped(self):
        self.assertEqual(spec_from('Example text:\n"tag @someone for more fun"\n"use #party tonight friends"').hook_examples, [])

    def test_brief_example_text_becomes_the_default_hook_when_there_is_no_speech(self):
        spec = spec_from('Example On-Screen Text:\n"Wait, why does she sound so good?"\n"Her voice is actually unreal."\n')
        p = plan.deterministic_plan(spec, "official_clip", [], 20.0)
        self.assertEqual(p.hook_text, "Wait, why does she sound so good?")
        self.assertEqual(p.caption.split("\n")[0], "Wait, why does she sound so good?")
        self.assertIn("Her voice is actually unreal.", p.hook_variants)

    def test_no_hook_heading_no_examples(self):
        self.assertEqual(spec_from('Say "this is a quote with words" anywhere').hook_examples, [])


class LayoutTests(unittest.TestCase):
    def test_parse_cropdetect_takes_last(self):
        out = "x crop=1080:1346:0:286\ny crop=1080:1350:0:284\n"
        self.assertEqual(build.parse_cropdetect(out), (1080, 1350, 0, 284))
        self.assertIsNone(build.parse_cropdetect("no crop here"))

    def test_choose_layout(self):
        self.assertEqual(build.choose_layout("auto", 1080, 1920), "crop")
        self.assertEqual(build.choose_layout("auto", 1080, 1350), "native")  # keeps its own shape, no blur
        self.assertEqual(build.choose_layout("auto", 1920, 1080), "native")
        self.assertEqual(build.choose_layout("crop", 1920, 1080), "crop")
        self.assertEqual(build.choose_layout("blur", 1920, 1080), "blur")  # only when asked for

    def test_ffmpeg_cmd_applies_crop_and_skips_overlay_input(self):
        cmd = build.ffmpeg_cmd(Path("a.mp4"), Path("o.mp4"), 0, 5, "blur", (1080, 1350, 0, 285), overlay=False)
        graph = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("crop=1080:1350:0:285,split=2", graph)
        self.assertNotIn("concat", cmd)
        self.assertNotIn("[ov]", graph)
        with_overlay = build.ffmpeg_cmd(Path("a.mp4"), Path("o.mp4"), 0, 5, "crop", None, overlay=True)
        self.assertIn("concat", with_overlay)


def make_barred_video(path, color_source="testsrc2", dark=False):
    """1080x1920 video whose real picture is 1080x1350, centred, with black bars above and below."""
    source = "color=c=0x101010:s=1080x1350:d=2" if dark else f"{color_source}=size=1080x1350:rate=15:duration=2"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", source,
         "-vf", "pad=1080:1920:0:285:black", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are required")
class BarCropTests(unittest.TestCase):
    def test_detects_centred_bars(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "bars.mp4"
            make_barred_video(video)
            crop = build.detect_content_crop(video, 0, 2, 1080, 1920)
            self.assertIsNotNone(crop)
            w, h, x, y = crop
            self.assertEqual(w, 1080)
            self.assertAlmostEqual(h, 1350, delta=6)
            self.assertAlmostEqual(y, 285, delta=6)

    def test_no_crop_for_full_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "full.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=15:duration=2",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)],
                check=True,
            )
            self.assertIsNone(build.detect_content_crop(video, 0, 2, 1080, 1920))

    def test_build_video_removes_bars_and_fills_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video = tmp_path / "bars.mp4"
            make_barred_video(video)
            out = tmp_path / "out" / "video.mp4"
            decided = build.build_video(video, out, 0.0, 2.0, "", [], "blur", overlays=False)
            self.assertEqual(decided["layout"], "blur")
            self.assertIsNotNone(decided["crop"])
            info = build.probe(out)
            self.assertEqual((info["width"], info["height"]), (1080, 1920))
            frame = tmp_path / "f.png"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "0.5", "-i", str(out), "-frames:v", "1", str(frame)], check=True)
            img = Image.open(frame).convert("RGB")
            # the old output had pure-black bars at the top; the blurred fill must not
            top = [sum(img.getpixel((x, 20))) / 3 for x in range(0, 1080, 90)]
            self.assertGreater(sum(top) / len(top), 25)
            self.assertFalse((out.parent / "overlay").exists())  # no overlay assets when overlays are off

    def test_qa_flags_black_bars_in_a_crop_layout_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            barred, clean = tmp_path / "barred.mp4", tmp_path / "clean.mp4"
            make_barred_video(barred)
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=15:duration=2",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clean)],
                check=True,
            )
            spec = CampaignSpec(no_black_bars=True)
            info = {"width": 1080, "height": 1920, "duration": 2.0}

            def result(path, layout):
                p = VideoPlan(hook_text="Hook", layout=layout)
                return {c.name: c for c in qa.run_checks(spec, p, info, video_path=path)}.get("no_black_bars")

            self.assertFalse(result(barred, "crop").ok)
            self.assertTrue(result(clean, "crop").ok)
            self.assertIsNone(result(barred, "blur"))  # blur fill has no bars by design; not checked
            no_rule = {c.name for c in qa.run_checks(CampaignSpec(), VideoPlan(hook_text="H", layout="crop"), info, video_path=barred)}
            self.assertNotIn("no_black_bars", no_rule)

    def test_overlays_still_work_after_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video = tmp_path / "bars.mp4"
            make_barred_video(video)
            out = tmp_path / "out" / "video.mp4"
            decided = build.build_video(video, out, 0.0, 2.0, "Hook text", [Segment(0, 2, "a few spoken words")], "auto", True)
            self.assertTrue(decided["overlays"])
            self.assertTrue((out.parent / "overlay" / "overlay.txt").exists())
            self.assertEqual(build.probe(out)["height"], 1920)


if __name__ == "__main__":
    unittest.main()
