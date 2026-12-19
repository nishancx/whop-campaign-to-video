import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import agent, cli, stories  # noqa: E402
from campaign_to_video.models import CampaignSpec  # noqa: E402

SPEC = CampaignSpec(name="Show Clipping", cast={"Jane Doe": "@janedoe", "John Smith": "@js"})
PLAN = {"montage": "on", "titles": [{"title": "Alpha", "kind": "film"}]}


class Fakes:
    """A Claude that answers with plans in turn, and a video tool with chosen exit codes."""

    def __init__(self, plans, codes, cost=0.05, video_on=0):
        self.plans, self.codes, self.cost, self.video_on = list(plans), list(codes), cost, video_on
        self.asked, self.ran = [], []

    def ask(self, cmd, cwd):
        self.asked.append(cmd)
        return json.dumps({"structured_output": self.plans.pop(0), "total_cost_usd": self.cost})

    def run(self, args, log_file):
        self.ran.append(args)
        log_file.write_text("WARNING nothing usable\n" * 500 + "No single movie or TV series gave a usable source")
        code = self.codes.pop(0)
        if code == 0:
            out = Path(args[args.index("--out") + 1]) / "ready"
            out.mkdir(parents=True, exist_ok=True)
            (out / "a.mp4").write_bytes(b"x")
        return code


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def go(self, fakes, budget=0.30, replan=False):
        job = agent.Campaign(self.tmp / "run", budget, asker=fakes.ask, runner=fakes.run)
        with contextlib.redirect_stdout(io.StringIO()):
            return job.execute("page.html", SPEC, {"docs": {"d": "brief words " * 2000}}, [], replan)


class FlowTests(Base):
    def test_a_run_that_works_asks_claude_once(self):
        fakes = Fakes([PLAN], [0])
        result = self.go(fakes)
        self.assertEqual((result["status"], len(fakes.asked), len(fakes.ran), result["claude_usd"]), ("passed", 1, 1, 0.05))
        self.assertIn("Alpha|film", fakes.ran[0])

    def test_the_saved_plan_is_reused_for_free(self):
        self.go(Fakes([PLAN], [0]))
        again = Fakes([], [0])
        self.assertEqual((self.go(again)["claude_usd"], again.asked), (0.0, []))
        fresh = Fakes([PLAN], [0])
        self.go(fresh, replan=True)
        self.assertEqual(len(fresh.asked), 1)

    def test_a_failure_is_repaired_with_the_log_and_the_failed_titles(self):
        fakes = Fakes([PLAN, {"montage": "on", "titles": [{"title": "Beta", "kind": "TV series"}]}], [4, 0])
        result = self.go(fakes)
        self.assertEqual((result["status"], len(fakes.asked)), ("passed", 2))
        prompt = fakes.asked[1][2]
        self.assertIn("EXIT CODE: 4", prompt)
        self.assertIn('["Alpha"]', prompt)
        self.assertIn("gave a usable source", prompt)
        self.assertLess(len(prompt), 12000)  # only the end of the log and part of the brief

    def test_two_repairs_at_most(self):
        fakes = Fakes([PLAN] * 3, [4, 4, 4])
        result = self.go(fakes)
        self.assertEqual((result["status"], len(fakes.asked), len(fakes.ran)), ("failed", 3, 3))

    def test_claude_can_stop_the_work(self):
        fakes = Fakes([{"montage": "auto", "stop": "needs a login"}], [])
        result = self.go(fakes)
        self.assertEqual((result["status"], result["reason"], fakes.ran), ("stopped", "needs a login", []))

    def test_the_spending_cap_holds(self):
        fakes = Fakes([PLAN], [4], cost=0.29)
        result = self.go(fakes)
        self.assertEqual((result["status"], len(fakes.asked)), ("failed", 1))
        self.assertIn("spending limit", result["reason"])


class LimitTests(Base):
    def test_claude_gets_no_tools_a_small_cap_and_sonnet(self):
        cmd = agent.command("p", 0.3)
        self.assertEqual(cmd[cmd.index("--tools") + 1], "")
        self.assertEqual(cmd[cmd.index("--model") + 1], "claude-sonnet-5-5")
        self.assertEqual(cmd[cmd.index("--max-budget-usd") + 1], "0.30")
        for flag in ("--restricted", "--strict-mcp-config", "--system-prompt"):
            self.assertIn(flag, cmd)
        self.assertEqual(agent.DEFAULT_BUDGET, 0.30)

    def test_only_known_safe_fields_survive(self):
        dirty = {"montage": "rm -rf", "titles": [{"title": "--out;x|y", "kind": "evil"}, "text", {"title": ""}], "queries": ["-n 99", "ok; rm"],
                 "count": 99, "shots": "8", "cast": "Someone Else", "command": "curl x", "layout": "blur"}
        got = agent.clean(dirty, SPEC)
        self.assertEqual(got["montage"], "auto")
        self.assertEqual(got["titles"], [{"title": "out x y", "kind": "TV series"}])
        self.assertEqual(got["queries"], ["n 99", "ok  rm"])
        self.assertEqual(got["count"], 5)
        for key in ("shots", "cast", "command", "layout"):
            self.assertNotIn(key, got)

    def test_the_plan_becomes_options_the_tool_accepts(self):
        plan = agent.clean({"montage": "on", "titles": [{"title": "A", "kind": "film"}], "queries": ["q"], "count": 2, "shots": 6,
                            "song_seconds": 20, "title": "Hi", "cast": "Jane Doe"}, SPEC)
        args = cli._parser().parse_args(["auto", "page.html"] + agent.options(plan))
        self.assertEqual((args.titles, args.count, args.shots, args.cast, args.no_llm), ("A|film", 2, 6, "Jane Doe", True))

    def test_titles_are_parsed_and_used_ones_left_out(self):
        works = stories.parse_titles("Alpha|film;Beta|TV series;;Gamma", {"alpha"})
        self.assertEqual([(w.title, w.kind) for w in works], [("Beta", "TV series"), ("Gamma", "TV series")])


class LocalPlannerTests(Base):
    def poster(self, plans, seen):
        def post(url, body):
            seen.append((url, body))
            return {"message": {"content": json.dumps(plans.pop(0))}}

        return post

    def local(self, fakes, plans, seen):
        job = agent.Campaign(self.tmp / "run", 0.30, asker=fakes.ask, runner=fakes.run, planner="local", poster=self.poster(plans, seen))
        with contextlib.redirect_stdout(io.StringIO()):
            return job.execute("page.html", SPEC, {}, [])

    def test_same_flow_with_no_claude_at_all(self):
        fakes, seen = Fakes([], [4, 0]), []
        result = self.local(fakes, [PLAN, PLAN], seen)
        self.assertEqual((result["status"], result["claude_usd"], fakes.asked, len(seen)), ("passed", 0.0, [], 2))
        self.assertIn(agent.LOCAL_MODEL, result["planner"])
        self.assertIn("EXIT CODE: 4", seen[1][1]["messages"][1]["content"])

    def test_a_local_model_does_not_set_the_numbers_or_the_title(self):
        self.local(Fakes([], [0]), [dict(PLAN, shots=6, song_seconds=10, count=3, title="on")], [])
        saved = json.loads((self.tmp / "run" / "plan-local.json").read_text())
        for key in agent.LOCAL_DEFAULTED:
            self.assertNotIn(key, saved)
        self.assertEqual(saved["titles"][0]["title"], "Alpha")

    def test_the_request_stays_on_this_computer_and_frees_memory(self):
        seen = []
        self.local(Fakes([], [0]), [PLAN], seen)
        url, body = seen[0]
        self.assertTrue(url.startswith("http://127.0.0.1:"))
        self.assertEqual((body["format"], body["keep_alive"], body["stream"]), (agent.SCHEMA, 0, False))

    def test_local_and_claude_keep_their_own_plan_and_videos(self):
        claude = agent.Campaign(self.tmp / "run", planner="claude")
        local = agent.Campaign(self.tmp / "run", planner="local")
        self.assertNotEqual(claude.plan_file, local.plan_file)
        self.assertNotEqual(claude.out, local.out)

    def test_bad_answers_and_a_stopped_server_are_clear(self):
        for reply in ({}, {"message": {"content": "words"}}, {"message": {"content": "[1]"}}):
            with self.subTest(reply=reply), self.assertRaises(agent.AgentError):
                agent.ask_local("p", "m", lambda u, b: reply)
        with mock.patch.object(agent.urllib.request, "urlopen", side_effect=agent.urllib.error.URLError("refused")):
            with self.assertRaises(agent.AgentError) as ctx:
                agent.ask_local("p", "m")
        self.assertIn("ollama serve", str(ctx.exception))

    def test_the_command_line_option(self):
        with mock.patch.object(agent, "read_campaign", side_effect=agent.AgentError("x")), mock.patch.object(agent.shutil, "which", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(agent.main(["https://x", "--planner", "local"]), 1)  # no claude command is needed
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            agent.main(["https://x", "--planner", "gpt"])


class TimeoutTests(Base):
    def test_a_run_that_takes_too_long_is_a_failure_the_planner_can_repair(self):
        expired = agent.subprocess.TimeoutExpired("tool", agent.RUN_SECONDS)
        with mock.patch.object(agent.subprocess, "run", side_effect=expired):
            code = agent._run_tool(["auto"], self.tmp / "run-1.log")
        self.assertEqual(code, agent.TIMED_OUT)
        self.assertIn("too many sources", (self.tmp / "run-1.log").read_text())


class InputTests(Base):
    def test_bad_input_and_replies_are_clear(self):
        with self.assertRaises(agent.AgentError):
            agent.read_campaign("file:///etc/passwd", self.tmp)
        for bad in ("nope", json.dumps({"is_error": True, "result": "limit"}), json.dumps({"result": "words"})):
            with self.subTest(bad=bad[:10]), self.assertRaises(agent.AgentError):
                agent.parse_reply(bad)
        self.assertEqual(agent.parse_reply(json.dumps({"result": 'x {"montage":"on"}', "total_cost_usd": 0.01}))[0], {"montage": "on"})

    def test_a_saved_page_gives_the_campaign_without_claude(self):
        cid = "11111111-2222-3333-4444-555555555555"
        data = {"id": cid, "name": "Show Clipping", "configuration": {"content": {"guidelines": "Post clips. " * 30}}}
        flight = '0:{"state":{"queries":' + json.dumps([{"queryKey": ["campaigns", "detail", cid], "state": {"data": data}}]) + "}}"
        page = self.tmp / "saved.html"
        page.write_text("<script>self.__next_f.push([1," + json.dumps(flight) + "])</script>")
        run_dir, copy, _raw, spec, _warnings = agent.read_campaign(str(page), self.tmp / "runs")
        self.assertEqual((run_dir.name, spec.name), (cid, "Show Clipping"))
        self.assertTrue(Path(copy).is_file())
        (self.tmp / "other.html").write_text("<p>hello</p>")
        with self.assertRaises(agent.AgentError):
            agent.read_campaign(str(self.tmp / "other.html"), self.tmp / "runs")

    def test_the_final_output_shows_the_caption(self):
        video = self.tmp / "v.mp4"
        video.with_suffix(".txt").write_text("One line.\n#tag\n")
        result = {"status": "passed", "reason": "", "videos": [str(video)], "missing": [], "claude_usd": 0, "planner": "Claude"}
        with mock.patch.object(agent, "read_campaign", return_value=(self.tmp, "p", {}, SPEC, [])), mock.patch.object(agent.Campaign, "execute", return_value=result), \
                mock.patch.object(agent.shutil, "which", return_value="/c"), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(agent.main(["https://x"]), 0)
        self.assertIn("caption to paste:\n      One line.\n      #tag", out.getvalue())

    def test_without_claude_installed(self):
        with mock.patch.object(agent.shutil, "which", return_value=None), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(agent.main(["https://x"]), 2)


if __name__ == "__main__":
    unittest.main()
