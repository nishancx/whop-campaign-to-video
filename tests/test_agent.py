import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import agent  # noqa: E402

PLAN = {"goal": "g", "rules": [], "footage": [], "steps": [], "checks": [], "blockers": []}


class FakeClaude:
    """Answers each phase in turn and records the commands it was given."""

    def __init__(self, answers, make_video=True, cost=0.5):
        self.answers, self.calls, self.make_video, self.cost = list(answers), [], make_video, cost

    def __call__(self, cmd, cwd, timeout):
        self.calls.append(cmd)
        if self.make_video and "final videos" in cmd[2]:
            (cwd / "out" / "ready").mkdir(parents=True, exist_ok=True)
            (cwd / "out" / "ready" / "a.mp4").write_bytes(b"x")
        answer = self.answers.pop(0)
        reply = {"result": "done", "session_id": f"s{len(self.calls)}", "total_cost_usd": self.cost}
        if isinstance(answer, dict):
            reply["structured_output"] = answer
        return json.dumps(reply)


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def run_with(self, claude, budget=10.0, minutes=30):
        return agent.Run(self.tmp / "run", agent.HOSTS, budget, minutes, runner=claude)

    def orchestrate(self, run):
        with contextlib.redirect_stdout(io.StringIO()):
            return agent.orchestrate(run, "https://contentrewards.com/c/campaigns/x")


class LimitTests(Base):
    def test_the_sandbox_is_required_and_cannot_be_left(self):
        box = agent.settings(self.tmp, agent.HOSTS)["sandbox"]
        self.assertTrue(box["enabled"] and box["failIfUnavailable"])
        self.assertFalse(box["allowUnsandboxedCommands"])
        self.assertIn(str(Path.home()), box["filesystem"]["denyRead"])
        self.assertEqual(box["filesystem"]["denyWrite"], [str(agent.REPO)])  # the whole project, including what you run
        self.assertEqual(box["network"]["allowedDomains"], agent.HOSTS)

    def test_every_command_ignores_user_settings_and_connectors_and_has_a_cap(self):
        cmd = agent.command("p", agent.WORK, Path("s.json"), 3.0)
        for flag in ("--restricted", "--strict-mcp-config"):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[cmd.index("--permission-mode") + 1], "dontAsk")
        self.assertEqual(cmd[cmd.index("--max-budget-usd") + 1], "3.00")
        self.assertNotIn("--dangerously-skip-permissions", cmd)
        self.assertNotIn("bypassPermissions", cmd)

    def test_a_work_folder_inside_the_project_is_refused(self):
        for inside in (agent.REPO, agent.REPO / "runs" / "x"):
            with self.assertRaises(agent.AgentError):
                agent.Run(inside, agent.HOSTS, 1.0, 1, runner=FakeClaude([]))
        self.assertNotIn(agent.REPO, agent.RUNS.parents)

    def test_the_settings_file_is_outside_the_work_folder(self):
        run = self.run_with(FakeClaude([]))
        self.assertNotIn(run.dir, run.settings_file.parents)

    def test_planning_and_reviewing_cannot_run_commands_or_write(self):
        claude = FakeClaude([PLAN, "x", {"verdict": "continue", "notes": []}, "x", {"verdict": "pass", "problems": []}])
        self.orchestrate(self.run_with(claude))
        tools = [c[c.index("--tools") + 1].split(",") for c in claude.calls]
        for index in (0, 2, 4):
            self.assertFalse({"Bash", "Write", "Edit"} & set(tools[index]), index)
        self.assertIn("Bash", tools[1])


class FlowTests(Base):
    def test_plan_gather_review_build_check(self):
        claude = FakeClaude([PLAN, "gathered", {"verdict": "change", "notes": ["use 1080p"]}, "built", {"verdict": "pass", "problems": []}])
        run = self.run_with(claude)
        result = self.orchestrate(run)
        self.assertEqual((result["status"], len(result["videos"]), len(claude.calls)), ("passed", 1, 5))
        build = claude.calls[3]
        self.assertEqual(build[build.index("--resume") + 1], "s2")  # the builder continues the gatherer's work
        self.assertIn("use 1080p", build[2])
        self.assertNotIn("--resume", claude.calls[2])  # the reviewer is a fresh Claude
        self.assertEqual(json.loads((run.dir / "plan.json").read_text()), PLAN)
        self.assertAlmostEqual(run.spent, 2.5)

    def test_a_stop_verdict_builds_nothing(self):
        claude = FakeClaude([PLAN, "x", {"verdict": "stop", "notes": ["footage needs a login"]}])
        result = self.orchestrate(self.run_with(claude))
        self.assertEqual((result["status"], result["problems"], len(claude.calls)), ("stopped", ["footage needs a login"], 3))

    def test_one_round_of_fixes_only(self):
        fix = {"verdict": "fix", "problems": ["no title"]}
        claude = FakeClaude([PLAN, "x", {"verdict": "continue", "notes": []}, "x", fix, "x", fix])
        result = self.orchestrate(self.run_with(claude))
        self.assertEqual((result["status"], len(claude.calls)), ("needs attention", 7))

    def test_no_video_is_never_reported_as_passed(self):
        claude = FakeClaude([PLAN, "x", {"verdict": "continue", "notes": []}, "x", {"verdict": "pass", "problems": []}], make_video=False)
        self.assertEqual(self.orchestrate(self.run_with(claude))["status"], "no video")

    def test_the_run_stops_when_the_money_or_time_is_gone(self):
        with self.assertRaises(agent.AgentError) as ctx:
            self.orchestrate(self.run_with(FakeClaude([PLAN, "x"], cost=6.0), budget=10.0))
        self.assertIn("spending limit", str(ctx.exception))
        with self.assertRaises(agent.AgentError):
            self.orchestrate(self.run_with(FakeClaude([]), minutes=0))


class ReplyTests(Base):
    def test_errors_and_missing_answers_are_clear(self):
        for bad in ("not json", json.dumps({"is_error": True, "result": "budget"}), json.dumps({"result": "no json here"})):
            with self.subTest(bad=bad[:20]), self.assertRaises(agent.AgentError):
                agent.parse_reply(bad, True)

    def test_json_in_the_text_is_read(self):
        reply = agent.parse_reply(json.dumps({"result": 'Here: {"verdict": "continue", "notes": []}'}), True)
        self.assertEqual(reply["data"]["verdict"], "continue")

    def test_input_is_a_saved_page_or_an_https_link(self):
        page = self.tmp / "p.html"
        page.write_text("x")
        self.assertIn("page.html", agent.prepare(str(page), self.tmp / "r"))
        self.assertTrue((self.tmp / "r" / "page.html").is_file())
        self.assertEqual(agent.prepare("https://contentrewards.com/x", self.tmp / "r"), "https://contentrewards.com/x")
        with self.assertRaises(agent.AgentError):
            agent.prepare("file:///etc/passwd", self.tmp / "r")

    def test_a_run_is_cheap_unless_you_ask_for_more(self):
        self.assertLessEqual(agent.DEFAULT_BUDGET, 2.0)
        self.assertEqual(agent.DEFAULT_MODEL, "sonnet")

    def test_without_claude_installed(self):
        with mock.patch.object(agent.shutil, "which", return_value=None), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(agent.main(["https://x"]), 2)


if __name__ == "__main__":
    unittest.main()
