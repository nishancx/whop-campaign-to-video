import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import build, guidelines, ocr, plan as planner, qa, sourcing, stories  # noqa: E402
from campaign_to_video.models import CampaignSpec, VideoPlan  # noqa: E402
from campaign_to_video.sourcing import Found  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def spec(**kw):
    base = dict(name="Prinz 'Song' Edits", description="Post emotional TV and film edits. Final goodbyes, losing someone.", min_len=6.0)
    base.update(kw)
    return CampaignSpec(**base)


class GuidelineFileTests(unittest.TestCase):
    def test_the_shipped_file_loads_and_holds_the_house_rules(self):
        data = guidelines.load()
        self.assertEqual(sorted(data["profiles"]), ["clip", "story_montage"])
        everything = data["all"]
        self.assertTrue(everything["source"]["english_us_only"])
        self.assertTrue(everything["source"]["real_footage_only"])
        self.assertEqual(everything["source"]["min_height"], 1080)
        self.assertTrue(everything["source"]["no_burned_subtitles"])
        self.assertEqual(everything["layout"]["shape"], "native")
        self.assertFalse(everything["layout"]["blur"])
        self.assertTrue(everything["captions"]["inside_picture"])
        self.assertTrue(data["profiles"]["story_montage"]["source"]["single_title"])

    def test_a_story_montage_resolves_to_one_title_and_a_story(self):
        rules = guidelines.resolve(spec(), "sound_edit", True)
        self.assertEqual(rules.profile, "story_montage")
        self.assertTrue(rules.single_title)
        self.assertEqual(rules.min_height, 1080)
        self.assertEqual(rules.story["shots"], 8)
        self.assertEqual(rules.story["order"], "time")
        self.assertEqual(rules.layout["shape"], "native")
        self.assertTrue(rules.audio["song_audio"])
        text = " ".join(rules.applied)
        for phrase in ("English-language", "real footage only", "1080p", "no source with subtitles", "single movie or TV series", "no blur", "inside the picture", "never in the middle"):
            self.assertIn(phrase, text)

    def test_other_videos_get_the_shared_rules_but_not_the_story(self):
        rules = guidelines.resolve(spec(), "official_clip", False)
        self.assertEqual(rules.profile, "clip")
        self.assertFalse(rules.single_title)
        self.assertEqual(rules.story, {})
        self.assertEqual(rules.layout["shape"], "native")

    def test_the_brief_can_tighten_the_rules(self):
        rules = guidelines.resolve(spec(provided_footage_only=True, no_black_bars=True), "sound_edit", True)
        self.assertIs(rules.source["search"], False)
        self.assertTrue(rules.layout["trim_black_bars"])

    def test_rules_round_trip_through_json(self):
        rules = guidelines.resolve(spec(), "sound_edit", True)
        again = guidelines.Rules.from_dict(json.loads(json.dumps(rules.to_dict())))
        self.assertEqual(again.to_dict(), rules.to_dict())

    def test_your_own_file_changes_the_rules(self):
        data = guidelines.load()
        data["all"]["source"]["min_height"] = 720
        data["profiles"]["story_montage"]["story"]["shots"] = 5
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mine.json"
            path.write_text(json.dumps(data))
            rules = planner.plan_rules(spec(), "sound_edit", True, path)
        self.assertEqual((rules.min_height, rules.story["shots"]), (720, 5))

    def test_a_bad_file_is_a_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            for body, expect in (
                ("not json", "cannot read"),
                (json.dumps({"all": {"colour": {}}}), "unknown section"),
                (json.dumps({"profiles": {"mystery": {}}}), "unknown profile"),
                (json.dumps({"all": {"layout": {"shape": "sphere"}}}), "layout shape"),
                (json.dumps({"all": {}, "profiles": {"clip": {"flavour": {}}}}), "unknown section"),
            ):
                path = Path(tmp) / "g.json"
                path.write_text(body)
                with self.subTest(body=body[:20]):
                    with self.assertRaises(guidelines.GuidelineError) as ctx:
                        guidelines.load(path)
                    self.assertIn(expect, str(ctx.exception))
        with self.assertRaises(guidelines.GuidelineError):
            guidelines.load(Path("/no/such/guidelines.json"))


class PlanStepLayoutTests(unittest.TestCase):
    def rules(self):
        return guidelines.resolve(spec(), "sound_edit", True)

    def test_wide_footage_keeps_its_shape_with_no_blur(self):
        layout, canvas = planner.decide_layout(self.rules(), 1920, 1080)
        self.assertEqual((layout, canvas), ("native", (1920, 1080)))

    def test_a_bigger_source_is_capped_at_the_rules_width(self):
        self.assertEqual(planner.decide_layout(self.rules(), 3840, 2160), ("native", (1920, 1080)))

    def test_a_smaller_source_is_not_stretched(self):
        self.assertEqual(planner.decide_layout(self.rules(), 1280, 720), ("native", (1280, 720)))

    def test_other_wide_shapes_keep_their_shape_too(self):
        self.assertEqual(planner.decide_layout(self.rules(), 1920, 800), ("native", (1920, 800)))
        self.assertEqual(planner.decide_layout(self.rules(), 1080, 1350), ("native", (1080, 1350)))

    def test_a_vertical_source_fills_the_frame(self):
        self.assertEqual(planner.decide_layout(self.rules(), 1080, 1920), ("crop", (1080, 1920)))

    def test_a_command_line_choice_wins_and_blur_only_when_asked(self):
        self.assertEqual(planner.decide_layout(self.rules(), 1920, 1080, "blur")[0], "blur")
        self.assertEqual(planner.decide_layout(self.rules(), 1920, 1080, "crop")[0], "crop")

    def test_the_guidelines_can_ask_for_blur_but_then_only_with_blur_allowed(self):
        rules = self.rules()
        rules.layout.update(shape="blur", blur=False)
        self.assertEqual(planner.decide_layout(rules, 1920, 1080)[0], "native")
        rules.layout.update(blur=True)
        self.assertEqual(planner.decide_layout(rules, 1920, 1080)[0], "blur")


class NativeBuildTests(unittest.TestCase):
    def test_native_ffmpeg_command_has_no_blur_and_uses_the_canvas_and_quality(self):
        cmd = build.ffmpeg_cmd(Path("a.mp4"), Path("o.mp4"), 0, 5, "native", None, True, canvas=(1920, 1080), crf=16)
        graph = cmd[cmd.index("-filter_complex") + 1]
        self.assertNotIn("boxblur", graph)
        self.assertIn("scale=1920:1080", graph)
        self.assertNotIn("1080:1920", graph)
        self.assertEqual(cmd[cmd.index("-crf") + 1], "16")

    def test_the_build_makes_no_layout_choice_of_its_own_when_told(self):
        cmd = build.ffmpeg_cmd(Path("a.mp4"), Path("o.mp4"), 0, 5, "crop", None, False)
        self.assertIn("scale=1080:1920", cmd[cmd.index("-filter_complex") + 1])
        self.assertEqual(cmd[cmd.index("-crf") + 1], "20")  # the default only when the plan gave none

    def test_wide_canvas_puts_hook_and_lyrics_inside_the_picture(self):
        words = build.CaptionEvent(0, 2, ["I", "give", "anything"], 1)
        frame = build.render_frame("Hook line", words, (1920, 1080))
        self.assertEqual(frame.size, (1920, 1080))
        box = frame.getbbox()
        self.assertIsNotNone(box)
        self.assertGreater(box[0], 100)  # margins on both sides
        self.assertLess(box[2], 1920 - 100)
        self.assertLess(box[3], 1080)  # nothing outside the picture
        low = frame.crop((0, 700, 1920, 1080)).getbbox()
        self.assertIsNotNone(low)  # the caption sits in the lower part

    def test_tall_canvas_is_unchanged(self):
        frame = build.render_frame(None, build.CaptionEvent(0, 1, ["a"], 0))
        self.assertEqual(frame.size, (build.WIDTH, build.HEIGHT))

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
    def test_a_real_wide_clip_stays_wide_and_sharp(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "wide.mp4"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:duration=4",
                            "-f", "lavfi", "-i", "sine=duration=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src)], check=True)
            out = Path(tmp) / "out" / "video.mp4"
            from campaign_to_video.models import Segment

            decided = build.build_video(src, out, 0.0, 3.0, "", [Segment(0.2, 2.5, "a line of words here")], "native", True, None, None, (1280, 720), 16)
            info = build.probe(out)
            self.assertEqual((info["width"], info["height"]), (1280, 720))
            self.assertEqual((decided["layout"], decided["canvas"]), ("native", [1280, 720]))
            self.assertIsNone(decided["crop"])
            self.assertAlmostEqual(info["duration"], 3.0, delta=0.2)


class PlanRuleCheckTests(unittest.TestCase):
    INFO = {"width": 1920, "height": 1080, "duration": 25.0}

    def run_checks(self, plan, **kw):
        return {c.name: c for c in qa.run_checks(spec(), plan, self.INFO, **kw)}

    def plan(self, story=None, layout="native", canvas=(1920, 1080)):
        rules = guidelines.resolve(spec(), "sound_edit", True).to_dict()
        return VideoPlan(hook_text="a line", layout=layout, canvas=list(canvas), rules=rules, story=story)

    def test_native_layout_passes_when_the_shape_is_kept(self):
        checks = self.run_checks(self.plan({"work": "Show", "kind": "TV series", "source_matches_work": True}))
        self.assertTrue(checks["original_shape_kept"].ok)
        self.assertNotIn("aspect_9_16", checks)

    def test_a_changed_shape_fails(self):
        plan = self.plan({"work": "Show", "kind": "TV series", "source_matches_work": True}, canvas=(1080, 1920))
        self.assertFalse(self.run_checks(plan)["original_shape_kept"].ok)

    def test_vertical_layouts_are_still_checked_for_9_16(self):
        checks = {c.name: c for c in qa.run_checks(spec(), VideoPlan(hook_text="h", layout="crop"), {"width": 1080, "height": 1920, "duration": 25.0})}
        self.assertTrue(checks["aspect_9_16"].ok)

    def test_a_story_needs_one_named_title(self):
        good = self.run_checks(self.plan({"work": "Six Feet Under", "kind": "TV series", "source_matches_work": True}))["story_from_one_title"]
        self.assertTrue(good.ok)
        self.assertIn("Six Feet Under", good.detail)
        self.assertFalse(self.run_checks(self.plan(None))["story_from_one_title"].ok)
        self.assertFalse(self.run_checks(self.plan({"work": "X", "source_matches_work": False}))["story_from_one_title"].ok)
        self.assertFalse(self.run_checks(self.plan({"kind": "film", "source_matches_work": True}))["story_from_one_title"].ok)

    def test_clip_rules_have_no_story_check(self):
        plan = VideoPlan(hook_text="h", layout="native", canvas=[1920, 1080], rules=guidelines.resolve(spec(), "official_clip", False).to_dict())
        self.assertNotIn("story_from_one_title", self.run_checks(plan))

    def test_blur_against_the_rules_fails(self):
        plan = self.plan({"work": "S", "source_matches_work": True}, layout="blur", canvas=(1080, 1920))
        self.assertFalse(self.run_checks(plan)["no_blur"].ok)


class StoryTitleTests(unittest.TestCase):
    def test_title_matching_needs_every_word(self):
        self.assertTrue(stories.title_matches("Six Feet Under - saddest scenes compilation", "Six Feet Under"))
        self.assertTrue(stories.title_matches("the best of rabbit hole (2010) emotional scenes", "Rabbit Hole"))
        self.assertFalse(stories.title_matches("Sad breakup movie scenes compilation", "Rabbit Hole"))
        self.assertFalse(stories.title_matches("Feet Under", "Six Feet Under"))
        self.assertFalse(stories.title_matches("anything", ""))

    def test_work_from_a_search_result(self):
        film = stories.as_work({"title": "Rabbit Hole (2010 film)", "snippet": "<span>Rabbit Hole</span> is a 2010 American drama film directed by"})
        self.assertEqual((film.title, film.kind), ("Rabbit Hole", "film"))
        show = stories.as_work({"title": "Six Feet Under (TV series)", "snippet": "Six Feet Under is an American drama television series created"})
        self.assertEqual((show.title, show.kind, show.word), ("Six Feet Under", "TV series", "tv series"))

    def test_lists_people_other_languages_and_non_titles_are_left_out(self):
        for result in (
            {"title": "List of The Office characters", "snippet": "is an American television series"},
            {"title": "Jon Snow (character)", "snippet": "is a main character in the American series"},
            {"title": "Indian television drama", "snippet": "Indian television dramas, also known as series"},
            {"title": "Mothering Sunday", "snippet": "is a 2021 Spanish drama film"},
            {"title": "Cooper Hoffman", "snippet": "is an American actor"},
            {"title": "Tom Blyth", "snippet": "Tom Blyth (born 1995) is an English actor. He starred in the television series"},
            {"title": "Show (season 2)", "snippet": "the second season of the American television series"},
        ):
            with self.subTest(title=result["title"]):
                self.assertIsNone(stories.as_work(result))

    def test_discovery_mixes_searches_ranks_by_page_views_and_skips_used_titles(self):
        pages = {
            "q1": [{"title": "Alpha (film)", "snippet": "an American drama film"}, {"title": "Beta (TV series)", "snippet": "an American television series"}],
            "q2": [{"title": "Gamma (film)", "snippet": "a British drama film"}, {"title": "Alpha (film)", "snippet": "an American drama film"}],
        }
        themes = [{"name": "grief"}]
        with mock.patch.dict(stories.WORK_SEARCHES, {"grief": ["q1", "q2"]}):
            got = stories.discover_works(spec(), themes, fetch=lambda q: pages[q], views=lambda page: {"Gamma (film)": 900, "Alpha (film)": 500, "Beta (TV series)": 100}[page])
            self.assertEqual([w.title for w in got], ["Gamma", "Alpha", "Beta"])  # one title each, best known first
            again = stories.discover_works(spec(), themes, used={"alpha"}, fetch=lambda q: pages[q], views=lambda p: 1)
        self.assertNotIn("Alpha", [w.title for w in again])

    def test_titles_are_saved_for_a_day_and_used_ones_are_still_left_out(self):
        calls = []
        result = [{"title": "Alpha (film)", "snippet": "an American drama film"}, {"title": "Beta (film)", "snippet": "an American drama film"}]

        def fetch(q):
            calls.append(q)
            return result

        themes = [{"name": "grief"}]
        with tempfile.TemporaryDirectory() as tmp:
            first = stories.discover_works(spec(), themes, fetch=fetch, views=lambda p: 5, cache=Path(tmp))
            count = len(calls)
            again = stories.discover_works(spec(), themes, used={"alpha"}, fetch=fetch, views=lambda p: 5, cache=Path(tmp))
        self.assertEqual(sorted(w.title for w in first), ["Alpha", "Beta"])
        self.assertEqual(len(calls), count)  # the second time nothing was asked
        self.assertEqual([w.title for w in again], ["Beta"])

    def test_a_rate_limit_is_waited_out(self):
        import urllib.error

        limited = urllib.error.HTTPError("u", 429, "Too Many", {}, None)
        ok = mock.MagicMock()
        ok.__enter__.return_value.read.return_value = json.dumps({"query": {"search": [{"title": "A"}]}}).encode()
        with mock.patch("urllib.request.urlopen", side_effect=[limited, ok]), mock.patch.object(stories.time, "sleep") as sleep:
            self.assertEqual(stories.fetch_wiki("q", pause=1.0), [{"title": "A"}])
        sleep.assert_called_once_with(1.0)

    def test_discovery_names_no_title_in_the_code(self):
        text = json.dumps(stories.WORK_SEARCHES).lower()
        for title in ("stranger things", "six feet under", "breaking bad", "avengers", "titanic"):
            self.assertNotIn(title, text)

    def test_search_failures_give_no_titles_not_a_crash(self):
        self.assertEqual(stories.discover_works(spec(), [{"name": "grief"}], fetch=lambda q: [], views=lambda p: 0), [])

    def test_story_queries_name_the_title_and_kind(self):
        queries = stories.story_queries(stories.Work("Rabbit Hole", "film"))
        self.assertTrue(all("Rabbit Hole" in q and "movie" in q for q in queries))

    def test_used_titles_are_remembered_per_campaign(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            self.assertEqual(stories.load_used(cache, "c1"), set())
            stories.save_used(cache, "c1", {"alpha", "beta"})
            self.assertEqual(stories.load_used(cache, "c1"), {"alpha", "beta"})
            self.assertEqual(stories.load_used(cache, "c2"), set())

    def test_page_views_are_summed_and_failures_are_zero(self):
        body = json.dumps({"items": [{"views": 100}, {"views": 50}]}).encode()
        with mock.patch("urllib.request.urlopen") as op:
            op.return_value.__enter__.return_value.read.return_value = body
            self.assertEqual(stories.fetch_popularity("Alpha (film)"), 150)
        with mock.patch("urllib.request.urlopen", side_effect=OSError("down")):
            pass
        import urllib.error

        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
            self.assertEqual(stories.fetch_popularity("Alpha (film)"), 0)


class SourcingFollowsRulesTests(unittest.TestCase):
    def found(self, vid, title="Rabbit Hole scenes compilation", views=500_000):
        return Found("youtube", vid, f"https://www.youtube.com/watch?v={vid}", title, "Fan", 400.0, views, query="rabbit hole movie saddest scenes compilation")

    def run_find(self, results, rules, work=None, verifier=None, inspector=None, tmp=None):
        tmp = tmp or Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        saved = []

        def downloader(item, folder, max_bytes):
            path = folder / f"{item.id}.mp4"
            path.write_bytes(b"x")
            saved.append(item.id)
            return [path]

        records = sourcing.find_footage(
            spec(), tmp, 1, montage=True, rules=rules, work=work, verifier=verifier, searcher=lambda q, p, n: results,
            downloader=downloader, inspector=inspector or (lambda i: i),
        )
        return records, saved

    def test_only_the_named_title_is_used(self):
        work = stories.Work("Rabbit Hole", "film")
        records, saved = self.run_find([self.found("other", "Titanic scenes compilation", 9_000_000), self.found("right")], {}, work=work)
        self.assertEqual(saved, ["right"])

    def test_no_video_of_the_title_means_no_footage(self):
        with self.assertRaises(sourcing.SourcingError):
            self.run_find([self.found("o", "Titanic scenes compilation")], {}, work=stories.Work("Rabbit Hole", "film"))

    def test_the_height_rule_is_applied_then_relaxed_only_if_nothing_better_exists(self):
        def inspector(item):
            item.height = {"low": 720, "mid": 800, "high": 1080}[item.id]
            return item

        rules = {"min_height": 1080, "fallback_min_height": 720}
        _, saved = self.run_find([self.found("low", views=9_000_000), self.found("high", views=1_000_000)], rules, inspector=inspector)
        self.assertEqual(saved, ["high"])
        with self.assertLogs("campaign_to_video.sourcing", level="WARNING") as logs:
            _, saved = self.run_find([self.found("low")], rules, inspector=inspector)
        self.assertEqual(saved, ["low"])  # the fallback, because no 1080p video exists
        self.assertTrue(any("1080p or better" in line for line in logs.output))

    def test_the_house_rules_have_no_lower_fallback_than_1080p(self):
        source = guidelines.resolve(spec(), "sound_edit", True).source
        self.assertEqual((source["min_height"], source["fallback_min_height"]), (1080, 1080))
        self.assertTrue(source["no_watermarks"])
        self.assertEqual(sourcing.picture_grade(1920, 800), 1080)
        self.assertEqual(sourcing.picture_grade(1280, 720), 720)

    def test_a_strict_height_without_a_fallback_leaves_nothing(self):
        def inspector(item):
            item.height = 720
            return item

        with self.assertRaises(sourcing.SourcingError):
            with self.assertLogs("campaign_to_video.sourcing", level="WARNING"):
                self.run_find([self.found("low")], {"min_height": 1080}, inspector=inspector)

    def test_the_view_rule(self):
        with self.assertRaises(sourcing.SourcingError):
            with self.assertLogs("campaign_to_video.sourcing", level="WARNING"):
                self.run_find([self.found("few", views=500)], {"min_views": 20000})
        _, saved = self.run_find([self.found("many", views=50_000)], {"min_views": 20000})
        self.assertEqual(saved, ["many"])

    def test_a_download_with_burned_in_subtitles_is_deleted_and_the_next_is_tried(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        verdicts = {"subs.mp4": "subtitles are burned into the picture"}
        with self.assertLogs("campaign_to_video.sourcing", level="WARNING") as logs:
            records, saved = self.run_find(
                [self.found("subs", views=9_000_000), self.found("clean", views=1_000_000)], {}, verifier=lambda p: verdicts.get(p.name), tmp=tmp)
        self.assertEqual(saved, ["subs", "clean"])
        self.assertEqual([r["id"] for r in records], ["clean"])
        self.assertFalse((tmp / "subs.mp4").exists())
        self.assertTrue(any("rejecting" in line and "subtitles" in line for line in logs.output))

    def test_reaction_and_review_videos_are_not_sources_when_the_rules_say_so(self):
        rules = guidelines.resolve(spec(), "sound_edit", True).source
        self.assertIn("reaction", rules["reject_words"])
        bad = self.found("r", "Funeral Scene | My Girl (1991) - Best Reactions Compilation & Curious Facts")
        self.assertEqual(sourcing.score(bad, min_seconds=90, montage=True, reject=rules["reject_words"]), -float("inf"))
        good = self.found("g", "My Girl (1991) funeral scene compilation")
        self.assertGreater(sourcing.score(good, min_seconds=90, montage=True, reject=rules["reject_words"]), 0)
        self.assertGreater(sourcing.score(bad, min_seconds=90, montage=True), -float("inf"))  # only the rules reject it
        _, saved = self.run_find([bad, self.found("g2", "Rabbit Hole saddest scenes compilation")], rules, work=None)
        self.assertEqual(saved, ["g2"])

    def test_a_single_scene_is_not_a_story_source_when_the_rules_want_a_compilation(self):
        rules = guidelines.resolve(spec(), "sound_edit", True).source
        one_scene = self.found("s", "Severance Season 2 Ending Scene")
        many = self.found("m", "Severance saddest scenes compilation")
        for rule_set in ({"require": rules["require_any_words"]},):
            self.assertEqual(sourcing.score(one_scene, min_seconds=90, montage=True, **rule_set), -float("inf"))
            self.assertGreater(sourcing.score(many, min_seconds=90, montage=True, **rule_set), 0)
        self.assertGreater(sourcing.score(one_scene, min_seconds=90, montage=True), -float("inf"))
        short = self.found("t")
        short.duration = 200.0
        _, saved = self.run_find([short, self.found("long", "Other sad scenes compilation")], rules, work=None)
        self.assertEqual(saved, ["long"])  # the rules' 240 s minimum

    def test_a_fight_scene_compilation_is_not_a_source_for_a_grief_story(self):
        rules = guidelines.resolve(spec(), "sound_edit", True).source
        self.assertIn("sad", rules["require_mood_words"])
        self.assertNotIn("mood_words", rules)
        kw = dict(min_seconds=90, montage=True, reject=rules["reject_words"], require=rules["require_any_words"], mood=rules["require_mood_words"])
        for title in ("Carrie: Powers & Fight Scenes | Carrie", "Carrie best scenes compilation", "Sad fight scenes compilation"):
            self.assertEqual(sourcing.score(self.found("x", title), **kw), -float("inf"), title)
        self.assertGreater(sourcing.score(self.found("y", "Carrie saddest scenes compilation"), **kw), 0)

    def test_the_mood_words_follow_the_briefs_theme(self):
        plain = guidelines.resolve(spec(name="Show 'Song' Edits", description="Clips of the show."), "sound_edit", True)
        self.assertNotIn("require_mood_words", plain.source)

    def test_the_english_and_real_rules_can_be_switched_off_by_the_guidelines(self):
        spanish, ai = self.found("es", "Rabbit Hole escenas español compilation"), self.found("ai", "Rabbit Hole AI generated scenes compilation")
        self.assertEqual(sourcing.score(spanish, min_seconds=90, montage=True, english=True), sourcing.score(spanish, min_seconds=90, montage=True, english=False) - 8)
        self.assertEqual(sourcing.score(ai, min_seconds=90, montage=True, real=True), -float("inf"))
        self.assertGreater(sourcing.score(ai, min_seconds=90, montage=True, real=False), -float("inf"))


class FixedMarkTests(unittest.TestCase):
    def frames(self, mark, count=12, seed=3):
        import random

        from PIL import Image, ImageDraw

        rng = random.Random(seed)
        out = []
        for i in range(count):
            img = Image.new("L", ocr.MARK_SIZE, 20 + (i * 53) % 200)  # a different shot each time
            draw = ImageDraw.Draw(img)
            for _ in range(30):
                x, y = rng.randrange(100, 500), rng.randrange(90, 260)
                draw.rectangle([x, y, x + 60, y + 40], fill=rng.randrange(255))
            if mark:
                for k in range(8):  # a small logo in the bottom-right corner
                    draw.rectangle([540 + k * 10, 320, 545 + k * 10, 345], fill=255, outline=0)
            out.append(img)
        return out

    def test_a_logo_that_stays_across_shots_is_found(self):
        found, detail = ocr.fixed_mark(Path("v.mp4"), self.frames(True))
        self.assertTrue(found)
        self.assertIn("bottom-right", detail)

    def test_changing_pictures_with_no_logo_are_clean(self):
        self.assertIs(ocr.fixed_mark(Path("v.mp4"), self.frames(False))[0], False)

    def test_one_held_shot_is_not_a_logo(self):
        still = self.frames(True, count=1) * 12
        self.assertIs(ocr.fixed_mark(Path("v.mp4"), still)[0], False)

    def test_black_bar_edges_are_not_a_logo(self):
        from PIL import ImageDraw

        frames = self.frames(False)
        for img in frames:
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 0, 640, 40], fill=0)
            draw.rectangle([0, 320, 640, 360], fill=0)
        self.assertIs(ocr.fixed_mark(Path("v.mp4"), frames)[0], False)

    def test_too_few_frames_gives_none(self):
        self.assertIsNone(ocr.fixed_mark(Path("v.mp4"), self.frames(True, count=2))[0])


class OcrTests(unittest.TestCase):
    def box(self, text, y, w=0.4, h=0.05, conf=1.0):
        return {"text": text, "x": 0.3, "y": y, "w": w, "h": h, "conf": conf}

    def test_a_wide_confident_line_low_in_the_picture_is_a_subtitle(self):
        self.assertTrue(ocr.subtitle_like([self.box("I still talk to you", 0.08)]))

    def test_other_text_is_not(self):
        for boxes in (
            [self.box("Title in the middle", 0.5)], [self.box("one", 0.08)], [self.box("tiny logo text", 0.05, w=0.05)],
            [self.box("faint low text", 0.08, conf=0.2)], [],
        ):
            with self.subTest(boxes=boxes):
                self.assertFalse(ocr.subtitle_like(boxes))

    def test_a_video_has_subtitles_when_enough_frames_do(self):
        frames = [Path(f"f{i}.png") for i in range(8)]
        reader = lambda imgs: [[self.box("a subtitle line", 0.08)] if i < 3 else [] for i, _ in enumerate(imgs)]  # noqa: E731
        found, detail = ocr.burned_subtitles(Path("v.mp4"), reader=reader, frames=frames)
        self.assertTrue(found)
        self.assertIn("3 of 8", detail)
        reader = lambda imgs: [[self.box("a subtitle line", 0.08)] if i < 1 else [] for i, _ in enumerate(imgs)]  # noqa: E731
        self.assertFalse(ocr.burned_subtitles(Path("v.mp4"), reader=reader, frames=frames)[0])

    def test_a_reader_that_cannot_run_gives_none_and_a_reason(self):
        def broken(imgs):
            raise ocr.OcrError("needs macOS")

        found, detail = ocr.burned_subtitles(Path("v.mp4"), reader=broken, frames=[Path("f.png")])
        self.assertIsNone(found)
        self.assertIn("needs macOS", detail)

    def test_no_frames_gives_none(self):
        self.assertIsNone(ocr.burned_subtitles(Path("v.mp4"), reader=lambda i: [], frames=[])[0])

    def test_unavailable_off_a_mac_without_swift(self):
        with mock.patch.object(ocr.sys, "platform", "linux"):
            self.assertFalse(ocr.available())
            with self.assertRaises(ocr.OcrError):
                ocr.read_text([Path("x.png")])

    @unittest.skipUnless(ocr.available() and shutil.which("swiftc") and HAS_FFMPEG, "needs macOS with swift")
    def test_the_real_reader_finds_a_subtitle_and_a_clean_picture(self):
        from PIL import Image, ImageDraw, ImageFont

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            clean, subs = tmp / "clean.png", tmp / "subs.png"
            Image.new("RGB", (1280, 720), (40, 60, 90)).save(clean)
            img = Image.new("RGB", (1280, 720), (40, 60, 90))
            font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 44)
            ImageDraw.Draw(img).text((330, 620), "I still talk to you sometimes", font=font, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
            img.save(subs)
            boxes = ocr.read_text([clean, subs], tmp)
            self.assertFalse(ocr.subtitle_like(boxes[0]))
            self.assertTrue(ocr.subtitle_like(boxes[1]))


if __name__ == "__main__":
    unittest.main()
