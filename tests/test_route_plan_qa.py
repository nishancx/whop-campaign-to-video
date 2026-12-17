import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import plan, qa  # noqa: E402
from campaign_to_video.models import CampaignSpec, Segment, VideoPlan  # noqa: E402
from campaign_to_video.route import route  # noqa: E402


def spec(**kw):
    base = dict(
        campaign_id="c1",
        name="Example Show",
        allowed_formats=["clipping"],
        footage_links=["https://drive.google.com/drive/folders/x"],
        min_len=15.0,
        max_len=60.0,
        required_text=["Watch Example Show"],
        required_hashtags=["#ExampleShow"],
        disclosure=["#Ad"],
        tags=["exampleshow"],
        banned_words=["Banana"],
    )
    base.update(kw)
    return CampaignSpec(**base)


SEGMENTS = [
    Segment(0, 6, "So we walked in and nobody knew what to expect."),
    Segment(6, 14, "Then he said the biggest mistake cost 5 million dollars!"),
    Segment(14, 22, "Why did nobody stop him? Here is how it happened."),
    Segment(22, 40, "And afterwards everyone just went home quietly."),
]


class RouteTests(unittest.TestCase):
    def test_official_clip_supported(self):
        r = route(spec())
        self.assertEqual(r.archetype, "official_clip")
        self.assertTrue(r.ok)

    def test_sound_edit_warns(self):
        r = route(spec(sound_required=True))
        self.assertEqual(r.archetype, "sound_edit")
        self.assertTrue(r.warnings)

    def test_blockers(self):
        self.assertFalse(route(spec(non_english=True)).ok)
        self.assertFalse(route(spec(thin_brief=True)).ok)
        self.assertFalse(route(spec(allowed_formats=["slideshow"], footage_links=[])).ok)
        self.assertEqual(route(spec(ai_policy="required")).archetype, "ai_video")
        self.assertFalse(route(spec(allowed_formats=["ugc_face"], footage_links=[], needs_face=True)).ok)


class PlanTests(unittest.TestCase):
    def test_pick_window_prefers_hooky_text(self):
        start, end = plan.pick_window(SEGMENTS, 15, 30, 40)
        self.assertGreaterEqual(end - start, 15)
        self.assertLessEqual(end - start, 30)
        self.assertLessEqual(start, 6)

    def test_pick_window_without_transcript(self):
        self.assertEqual(plan.pick_window([], 15, 30, 40), (0.0, 25.0))
        self.assertEqual(plan.pick_window([], None, None, 10), (0.0, 10.0))

    def test_hook_from_text(self):
        self.assertEqual(plan.hook_from_text("Short one. Second sentence."), "Short one.")
        self.assertTrue(plan.hook_from_text("a b c d e f g h i j k l").endswith("…"))
        self.assertEqual(plan.hook_from_text(""), "")

    def test_caption_order_and_dedupe(self):
        s = spec(required_hashtags=["#Ad", "#ExampleShow"])
        caption = plan.build_caption(s, "A line")
        lines = caption.split("\n")
        self.assertEqual(lines[0], "A line")
        self.assertEqual(lines[1], "Watch Example Show")
        self.assertEqual(lines[2], "#Ad #ExampleShow @exampleshow")

    def test_disclosure_any_own_line_no_other_hashtags(self):
        s = spec(
            disclosure=["#Ad", "#Advertisement"],
            required_hashtags=["#Extra"],
            disclosure_any=True,
            disclosure_own_line=True,
            no_other_hashtags=True,
            required_text=[],
        )
        lines = plan.build_caption(s, "A line").split("\n")
        self.assertEqual(lines, ["A line", "@exampleshow", "#Ad"])
        p = plan.deterministic_plan(s, "official_clip", SEGMENTS, 40)
        info = {"width": 1080, "height": 1920, "duration": p.end - p.start}
        failed = {c.name for c in qa.run_checks(s, p, info) if not c.ok}
        self.assertNotIn("disclosure_own_line", failed)
        self.assertNotIn("no_other_hashtags", failed)

    def test_qa_catches_shared_line_and_extra_hashtags(self):
        s = spec(disclosure_own_line=True, no_other_hashtags=True, required_hashtags=[])
        p = VideoPlan(hook_text="Hook", caption="Text\n#Ad #Extra")
        failed = {c.name for c in qa.run_checks(s, p, {"width": 1080, "height": 1920, "duration": 20}) if not c.ok}
        self.assertTrue({"disclosure_own_line", "no_other_hashtags"} <= failed)

    def test_caption_keyword_added_when_missing(self):
        s = spec(caption_keywords=["Boxabl", "Casita"])
        self.assertEqual(plan.ensure_keywords(s, "Big moment"), "Big moment | Boxabl")
        self.assertEqual(plan.ensure_keywords(s, "Inside the Casita"), "Inside the Casita")
        # an @handle alone does not satisfy the rule
        self.assertEqual(plan.ensure_keywords(s, "Look @boxabl"), "Look @boxabl | Boxabl")
        self.assertEqual(plan.ensure_keywords(spec(), "Big moment"), "Big moment")

    def test_plan_caption_passes_relevance_check(self):
        s = spec(caption_keywords=["Boxabl"])
        p = plan.deterministic_plan(s, "official_clip", SEGMENTS, 40)
        info = {"width": 1080, "height": 1920, "duration": p.end - p.start}
        checks = {c.name: c for c in qa.run_checks(s, p, info)}
        self.assertTrue(checks["caption_relevance"].ok)

    def test_hashtags_last_puts_mentions_before_tags(self):
        caption = plan.build_caption(spec(hashtags_last=True), "A line")
        self.assertEqual(caption.split("\n")[-1], "#Ad #ExampleShow")
        self.assertIn("@exampleshow", caption)

    def test_deterministic_plan_passes_qa(self):
        p = plan.deterministic_plan(spec(), "official_clip", SEGMENTS, 40)
        info = {"width": 1080, "height": 1920, "duration": p.end - p.start}
        self.assertTrue(qa.summarise(qa.run_checks(spec(), p, info))["passed"])

    def test_llm_plan_valid_and_fallback(self):
        good = lambda s, u: '{"start": 6, "end": 28, "hook_text": "He lost 5 million", "hook_variants": ["a","b"], "caption_body": "Wild."}'  # noqa: E731
        p = plan.llm_plan(spec(), "official_clip", SEGMENTS, 40, good)
        self.assertEqual(p.source, "claude")
        self.assertIn("Watch Example Show", p.caption)

        bad_len = lambda s, u: '{"start": 0, "end": 5, "hook_text": "x"}'  # noqa: E731
        self.assertEqual(plan.llm_plan(spec(), "official_clip", SEGMENTS, 40, bad_len).source, "deterministic")
        garbage = lambda s, u: "not json"  # noqa: E731
        self.assertTrue(plan.llm_plan(spec(), "official_clip", SEGMENTS, 40, garbage).notes)


class QATests(unittest.TestCase):
    def good_plan(self):
        return VideoPlan(
            hook_text="Big hook",
            caption="Watch Example Show\n#Ad #ExampleShow @exampleshow",
        )

    def names_failed(self, p, info, s=None):
        checks = qa.run_checks(s or spec(), p, info)
        return {c.name for c in checks if not c.ok}

    def test_all_pass(self):
        self.assertEqual(self.names_failed(self.good_plan(), {"width": 1080, "height": 1920, "duration": 20}), set())

    def test_failures(self):
        p = self.good_plan()
        p.caption = "Banana\n#Other"
        failed = self.names_failed(p, {"width": 1920, "height": 1080, "duration": 5})
        self.assertTrue(
            {"min_length", "aspect_9_16", "required_caption_text", "required_hashtags", "disclosure", "tag_mentions", "banned_words"}
            <= failed
        )

    def test_hashtags_last_check(self):
        s = spec(hashtags_last=True)
        p = self.good_plan()  # ends with a mention
        self.assertIn("hashtags_last", self.names_failed(p, {"width": 1080, "height": 1920, "duration": 20}, s))
        p.caption = "Watch Example Show @exampleshow\n#Ad #ExampleShow"
        self.assertNotIn("hashtags_last", self.names_failed(p, {"width": 1080, "height": 1920, "duration": 20}, s))

    def test_english_only_check(self):
        s = spec(english_only=True)
        info = {"width": 1080, "height": 1920, "duration": 20}
        spanish = "Promovirajte novu pjesmu kroz kreativne videe na TikToku danas svima odmah"
        checks = qa.run_checks(s, self.good_plan(), info, spanish)
        self.assertIn("english_only", {c.name for c in checks if not c.ok})
        english = "This is the story of how the team won it all in the end."
        checks = qa.run_checks(s, self.good_plan(), info, english)
        self.assertNotIn("english_only", {c.name for c in checks if not c.ok})

    def test_manual_review_lists_unverifiable_rules(self):
        s = spec(official_footage_only=True, no_ai_voice=True, rejection_rules=["No reposts"], tier1_percent=40)
        items = qa.manual_review(s)
        self.assertEqual(len(items), 4)
        self.assertTrue(any("approved footage folder" in i for i in items))
        self.assertIn("manual_review", qa.summarise([], s))

    def test_caption_relevance_fails_on_tag_only(self):
        s = spec(caption_keywords=["Boxabl"], required_text=[], required_hashtags=[], disclosure=[], tags=["boxabl"])
        p = self.good_plan()
        p.caption = "Big moment\n@boxabl"
        self.assertIn("caption_relevance", self.names_failed(p, {"width": 1080, "height": 1920, "duration": 20}, s))

    def test_banned_hashtag_is_caught(self):
        s = spec(banned_words=["#Ad"])
        p = self.good_plan()  # caption contains #Ad
        self.assertIn("banned_words", self.names_failed(p, {"width": 1080, "height": 1920, "duration": 20}, s))

    def test_missing_hook(self):
        p = self.good_plan()
        p.hook_text = " "
        self.assertIn("hook_text_in_first_3s", self.names_failed(p, {"width": 1080, "height": 1920, "duration": 20}))


if __name__ == "__main__":
    unittest.main()
