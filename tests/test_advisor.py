import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import advisor, agent, auto, cli, sourcing  # noqa: E402
from campaign_to_video.models import CampaignSpec  # noqa: E402
from campaign_to_video.sourcing import Found  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def model(*answers):
    """A poster that answers in turn and records the requests."""
    seen, queue = [], list(answers)

    def post(url, body):
        seen.append((url, body))
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return {"message": {"content": json.dumps(answer)}}

    post.seen = seen
    return post


def found(*titles):
    return [Found("youtube", str(i), "u", t, "c", 100.0, 1000) for i, t in enumerate(titles)]


class ScreenTests(unittest.TestCase):
    def test_the_model_reorders_and_drops_results(self):
        post = model({"keep": [2, 0, 2, 99]})
        got = advisor.Advisor("m", poster=post).screen("Alpha", found("a", "b", "c"))
        self.assertEqual([c.title for c in got], ["c", "a"])
        self.assertTrue(post.seen[0][0].startswith("http://127.0.0.1:"))

    def test_no_answer_or_nothing_liked_keeps_the_ranking(self):
        for answer in ({"keep": []}, urllib.error.URLError("down"), {"other": 1}):
            with self.subTest(answer=str(answer)), contextlib.redirect_stderr(io.StringIO()):
                got = advisor.Advisor("m", poster=model(answer)).screen("Alpha", found("a", "b"))
            self.assertEqual([c.title for c in got], ["a", "b"])

    def test_screen_cannot_bring_back_what_the_rules_removed(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        with self.assertRaises(sourcing.SourcingError):
            sourcing.find_footage(
                CampaignSpec(name="x"), tmp, 1, searcher=lambda q, p, n: found("a"), queries=["q"],
                screen=lambda ranked: [], downloader=lambda *a: [], inspector=lambda i: i,
            )


class PlanChangeTests(unittest.TestCase):
    def test_new_titles_without_the_failed_ones(self):
        post = model({"titles": [{"title": "Alpha", "kind": "film"}, {"title": "Gamma", "kind": "film"}, {"title": "gamma", "kind": "film"}, {"title": ""}]})
        got = advisor.Advisor("m", poster=post).change_titles("sad", ["Alpha"], [("Beta", "TV series")], "nothing")
        self.assertEqual(got, [("Gamma", "film")])

    def test_no_answer_leaves_the_plan_alone(self):
        got = advisor.Advisor("m", poster=model(OSError("x"))).change_titles("g", [], [("Beta", "film")], "t")
        self.assertEqual(got, [("Beta", "film")])


class StatusTests(unittest.TestCase):
    def test_status_is_written_and_shown_by_the_agent(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "campaign-1"
            helper = advisor.Advisor("m", run / "status-local.json")
            helper.status("search", "Alpha")
            helper.status("check source", "x.mp4: fine")
            data = json.loads((run / "status-local.json").read_text())
            self.assertEqual((data["now"]["step"], len(data["history"])), ("check source", 2))
            text = agent.status_text(Path(tmp))
            self.assertIn("campaign-1", text)
            self.assertIn("search: Alpha", text)
            self.assertIn("no run", agent.status_text(Path(tmp) / "none"))


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
class JudgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.video = self.tmp / "v.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=10:duration=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(self.video)], check=True)

    def test_frames_are_sent_and_a_rejection_is_returned(self):
        post = model({"ok": False, "problem": "channel name in the corner"})
        ok, problem = advisor.Advisor("m", poster=post).judge(self.video, "q", "check source")
        self.assertEqual((ok, problem), (False, "channel name in the corner"))
        self.assertEqual(len(post.seen[0][1]["messages"][1]["images"]), advisor.FRAMES)

    def test_a_model_that_cannot_answer_does_not_block(self):
        self.assertEqual(advisor.Advisor("m", poster=model(OSError("x"))).judge(self.video, "q", "s"), (True, ""))
        self.assertEqual(advisor.Advisor("m", poster=model()).judge(self.tmp / "missing.mp4", "q", "s"), (True, ""))

    def test_a_rejected_final_video_counts_as_failed(self):
        checklist = self.tmp / "c.txt"
        checklist.write_text("list\n")
        item = auto.Made(self.video, self.tmp / "c", checklist, 4.0, True, [], "")
        helper = advisor.Advisor("m", poster=model({"ok": False, "problem": "reaction faces"}))
        with mock.patch.object(auto, "make_advisor", return_value=helper):
            auto._review(mock.Mock(), [item], "sad scenes")
        self.assertFalse(item.qa_passed)
        self.assertIn("reaction faces", checklist.read_text())


class WiringTests(unittest.TestCase):
    def test_a_local_run_uses_the_advisor_and_claude_does_not_unless_asked(self):
        with tempfile.TemporaryDirectory() as tmp:
            local = agent.Campaign(Path(tmp), planner="local")
            args = cli._parser().parse_args(["auto", "p.html"] + local.advising())
            self.assertEqual((args.advisor, args.status_file.name), (agent.LOCAL_MODEL, "status-local.json"))
            self.assertIsNotNone(auto.make_advisor(args))
            self.assertEqual(agent.Campaign(Path(tmp)).advising(), [])
            self.assertTrue(agent.Campaign(Path(tmp), advisor=True).advising())
            self.assertEqual(agent.Campaign(Path(tmp), planner="local", advisor=False).advising(), [])
        self.assertIsNone(auto.make_advisor(cli._parser().parse_args(["auto", "p.html"])))

    def test_status_needs_no_campaign(self):
        with contextlib.redirect_stdout(io.StringIO()) as out, mock.patch.object(agent, "RUNS", Path("/no/such/runs")):
            self.assertEqual(agent.main(["--status"]), 0)
        self.assertIn("no run", out.getvalue())
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            agent.main([])


if __name__ == "__main__":
    unittest.main()
