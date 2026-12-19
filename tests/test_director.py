import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import agent, cli, director, stories  # noqa: E402
from campaign_to_video.models import CampaignSpec, Segment  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
LINES = [Segment(1.0, 3.0, "do they let you hear me"), Segment(3.0, 5.0, "i still talk to you"), Segment(5.0, 7.0, "you are by my side")]


def shots(n=8, length=2.0):
    return [director.Shot(i, Path(f"s{i}.mp4"), 1.0, length, "Show") for i in range(1, n + 1)]


def plan(*pairs, usable=True):
    return {"usable": usable, "why": "no bond", "relationship": "A and B", "story": "s",
            "beats": [{"line": line, "shot": shot, "motion": "push_in", "tone": "memory", "enter": "cut"} for line, shot in pairs]}


class EditPlanTests(unittest.TestCase):
    def test_beats_cut_where_lines_start_and_fill_the_video(self):
        beats = director.to_beats(plan((1, 3), (2, 1), (2, 2), (3, 5)), shots(), LINES, 8.0)
        self.assertEqual([b.shot.number for b in beats], [3, 1, 2, 5])
        self.assertEqual([b.start for b in beats], [0.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(beats[-1].start + beats[-1].length, 8.0)

    def test_the_director_can_refuse_the_footage(self):
        with self.assertRaises(director.DirectorError) as ctx:
            director.to_beats(plan(usable=False), shots(), LINES, 8.0)
        self.assertIn("no bond", str(ctx.exception))

    def test_unknown_repeated_and_extra_shots_are_dropped(self):
        messy = plan((1, 1), (1, 1), (1, 99), (9, 2), (2, 2), (2, 3), (2, 4), (2, 5), (3, 6))
        messy["beats"][0].update(motion="spin", tone="neon", enter="explode")
        beats = director.to_beats(messy, shots(), LINES, 8.0)
        self.assertEqual([b.shot.number for b in beats], [1, 2, 3, 4, 6])
        self.assertEqual((beats[0].motion, beats[0].tone, beats[0].enter), ("still", "normal", "cut"))

    def test_too_few_shots_is_no_edit(self):
        with self.assertRaises(director.DirectorError):
            director.to_beats(plan((1, 1)), shots(), LINES, 8.0)

    def test_a_line_without_a_shot_is_held_by_the_one_before(self):
        beats = director.to_beats(plan((1, 1), (1, 2), (3, 3), (3, 4)), shots(), LINES, 8.0)
        self.assertAlmostEqual(beats[-1].start + beats[-1].length, 8.0)
        for a, b in zip(beats, beats[1:]):
            self.assertAlmostEqual(a.start + a.length, b.start, places=2)

    def test_filters_follow_the_choices(self):
        shot = director.Shot(1, Path("a"), 0, 1.0)
        text = director.filters(director.Beat(0, 3.0, shot, "push_in", "loss", "flash"), 1920, 1080)
        for part in ("setpts=2.000*PTS", "zoompan", "saturation=0.6", "color=white", "tpad"):
            self.assertIn(part, text)
        plain = director.filters(director.Beat(0, 1.0, shot), 1920, 1080)
        self.assertNotIn("zoompan", plain)
        self.assertNotIn("setpts", plain)


class CaptionTests(unittest.TestCase):
    def test_the_caption_is_one_clean_line(self):
        self.assertEqual(director.caption_line(' "He kept\nthe book."  #sad @someone '), "He kept the book.")
        self.assertEqual(len(director.caption_line("a" * 400)), 150)
        self.assertEqual(director.caption_line(None), "")
        self.assertIn("caption", director.SCHEMA["required"])

    def test_the_pipeline_takes_the_caption_line(self):
        args = cli._parser().parse_args(["make-video", "u", "--caption-line", "He kept the book."])
        self.assertEqual(args.caption_line, "He kept the book.")


class TextShotTests(unittest.TestCase):
    def box(self, text, x=0.3, w=0.3, conf=1.0):
        return {"text": text, "x": x, "y": 0.4, "w": w, "h": 0.1, "conf": conf}

    def test_title_cards_and_names_are_text(self):
        self.assertTrue(director.has_text([self.box("Raphael")]))
        self.assertTrue(director.has_text([self.box("Season 6", x=0.45, w=0.09)]))

    def test_small_or_uncertain_marks_in_a_corner_are_not(self):
        self.assertFalse(director.has_text([self.box("exit", x=0.02, w=0.05), self.box("smudge", conf=0.2), self.box("ab")]))

    def test_shots_with_text_are_left_out(self):
        got = director.drop_text_shots([director.Shot(i, Path("a"), 0, 2, frame=Path(f"{i}.jpg")) for i in (1, 2)], Path("c"),
                                       reader=lambda paths: [[self.box("Raphael")], []])
        self.assertEqual([s.number for s in got], [2])


class RelationshipTests(unittest.TestCase):
    def test_searches_ask_for_the_two_people_happy_and_lost(self):
        work = stories.parse_titles("Up|film|Carl and Ellie")[0]
        self.assertEqual((work.title, work.kind, work.relationship), ("Up", "film", "Carl and Ellie"))
        queries = stories.scene_queries(work)
        self.assertTrue(all("Carl and Ellie Up" in q for q in queries))
        self.assertTrue(any("happy" in q for q in queries) and any("death" in q for q in queries))

    def test_the_plan_carries_the_relationship_and_turns_the_director_on(self):
        clean = agent.clean({"montage": "on", "titles": [{"title": "Up", "kind": "film", "relationship": "Carl and Ellie;|x"}]}, CampaignSpec(name="x"))
        args = cli._parser().parse_args(["auto", "p"] + agent.options(clean))
        self.assertEqual(stories.parse_titles(args.titles)[0].relationship, "Carl and Ellie  x")
        with tempfile.TemporaryDirectory() as tmp:
            seen = []
            job = agent.Campaign(Path(tmp), runner=lambda a, log: seen.append(a) or 0, asker=None)
            job.saved_plan = lambda spec: clean
            job.videos = lambda: ["v"]
            job.execute("p", CampaignSpec(name="x"), {}, [])
        self.assertEqual(seen[0][seen[0].index("--director") + 1], "claude")
        self.assertEqual(cli._parser().parse_args(["auto", "p"]).director, "off")


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
class RealEditTests(unittest.TestCase):
    def test_footage_is_looked_at_directed_and_rendered(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "scene.mp4"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=15:duration=40", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)], check=True)
            cuts = [float(t) for t in range(0, 40, 3)]
            seen = {}

            def asker(prompt, sheets):
                seen["prompt"], seen["sheets"] = prompt, len(sheets)
                return plan((1, 1), (1, 2), (2, 3), (3, 4), (3, 5)), 0.05

            original = director.list_shots
            director.list_shots = lambda sources: original(sources, cutter=lambda p: cuts)
            drop = director.drop_text_shots
            director.drop_text_shots = lambda s, cache: s
            try:
                result = director.direct([(src, "Show happy scene")], LINES, 8.0, "goal", tmp / "out.mp4", tmp / "work", asker=asker)
            finally:
                director.list_shots, director.drop_text_shots = original, drop
            info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration", "-of", "json", str(tmp / "out.mp4")], capture_output=True, text=True).stdout)
            self.assertAlmostEqual(float(info["format"]["duration"]), 8.0, delta=0.15)
            self.assertEqual(sorted(s["codec_type"] for s in info["streams"]), ["audio", "video"])
            self.assertIn("do they let you hear me", seen["prompt"])
            self.assertEqual((seen["sheets"], result["cost_usd"]), (1, 0.05))
            self.assertTrue((tmp / "work" / "spent.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()


class IdeaRoundTests(unittest.TestCase):
    CHOICE = {"title": "Up", "kind": "film", "relationship": "Carl and Ellie", "opening_moment": "m", "idea": "i"}

    def model(self, choices, ranking):
        asked = []

        def ask(prompt, shape):
            asked.append((prompt, shape))
            if shape is None:
                return "open on a face"
            if "choices" in shape["properties"]:
                return {"choices": choices}
            if "score" in shape["properties"]:
                return {"story": "s", "moments": ["a"], "hook": "h", "weakness": "w", "score": 7}
            return {"ranking": ranking, "why": "clear bond", "improvement": "start closer"}

        return ask, asked

    def test_think_first_then_choices_each_elaborated_then_a_pick(self):
        from campaign_to_video import ideas

        choices = [self.CHOICE, dict(self.CHOICE, title="Coco", relationship="Miguel and Coco"), dict(self.CHOICE, title="Arrival")]
        ask, asked = self.model(choices, [2, 2, 9])
        with tempfile.TemporaryDirectory() as tmp:
            plan = ideas.rounds("BRIEF", ask, Path(tmp) / "ideas.json")
            record = json.loads((Path(tmp) / "ideas.json").read_text())
        self.assertEqual(len(asked), 1 + 1 + 3 + 1)
        self.assertIsNone(asked[0][1])  # the first round is free thinking
        self.assertIn("open on a face", asked[1][0])  # and it feeds the next
        self.assertEqual([t["title"] for t in plan["titles"]], ["Coco", "Up", "Arrival"])
        self.assertEqual(record["pick"]["improvement"], "start closer")
        self.assertEqual(record["choices"][0]["elaboration"]["score"], 7)

    def test_one_choice_is_not_a_choice(self):
        from campaign_to_video import ideas

        ask, _ = self.model([self.CHOICE], [1])
        with self.assertRaises(ideas.IdeasError):
            ideas.rounds("B", ask)

    def test_a_local_edit_campaign_is_talked_through_and_the_model_unloaded(self):
        calls = []

        def post(url, body):
            calls.append((url, body))
            if url.endswith("/generate"):
                return {}
            shape = body.get("format")
            if shape is None:
                content = "points"
            elif "choices" in shape["properties"]:
                content = json.dumps({"choices": [self.CHOICE, dict(self.CHOICE, title="Coco")]})
            elif "score" in shape["properties"]:
                content = json.dumps({"story": "s", "moments": [], "hook": "h", "weakness": "w", "score": 5})
            else:
                content = json.dumps({"ranking": [1], "why": "w", "improvement": "i"})
            return {"message": {"content": content}}

        spec = CampaignSpec(name="Singer 'Song' Edits", description="emotional edits")
        with tempfile.TemporaryDirectory() as tmp:
            job = agent.Campaign(Path(tmp), planner="local", poster=post, runner=lambda a, log: 0)
            job.videos = lambda: ["v"]
            job.execute("p", spec, {}, [])
            saved = json.loads((Path(tmp) / "plan-local.json").read_text())
            self.assertTrue((Path(tmp) / "ideas.json").is_file())
        self.assertEqual(saved["titles"][0]["relationship"], "Carl and Ellie")
        self.assertTrue(calls[-1][0].endswith("/api/generate"))
        self.assertEqual(calls[-1][1]["keep_alive"], 0)
        self.assertFalse(job.story_brief(CampaignSpec(name="Show Clipping", footage_links=["x"])))
