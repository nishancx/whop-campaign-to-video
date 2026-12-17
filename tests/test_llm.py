import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import cli, extract, llm, plan  # noqa: E402
from campaign_to_video.llm import FallbackClient, LLMError  # noqa: E402
from campaign_to_video.models import CampaignSpec, Segment  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
CID = "11111111-2222-3333-4444-555555555555"
GOOD_PLAN = '{"start": 0, "end": 18, "hook_text": "He lost five million", "hook_variants": ["a", "b"], "caption_body": "Wild moment."}'
SHORT_PLAN = '{"start": 0, "end": 7, "hook_text": "He lost five million", "hook_variants": ["a", "b"], "caption_body": "Wild moment."}'  # fits the 8 s test video
SEGMENTS = [Segment(0, 20, "The biggest mistake cost five million dollars today.")]


LLM_VARIABLES = ("QWEN_API_KEY", "DASHSCOPE_API_KEY", "QWEN_BASE_URL", "QWEN_MODEL", "ANTHROPIC_API_KEY", "CLAUDE_MODEL", "LLM_PROVIDER")


def env(**values):
    """Drop every LLM variable, then set the given ones, so a key on this machine cannot leak into a test.

    PATH and the rest stay, because the CLI tests run ffmpeg.
    """
    clean = {k: v for k, v in os.environ.items() if k not in LLM_VARIABLES}
    clean.update(values)
    return mock.patch.dict(os.environ, clean, clear=True)


def fake(text=None, error=None):
    """A provider stand-in that records how often it was called."""

    def client(system, user):
        client.calls += 1
        if error:
            raise error
        return text

    client.calls = 0
    return client


class AvailabilityTests(unittest.TestCase):
    def test_no_keys_means_no_clients(self):
        with env():
            self.assertIsNone(llm.qwen_client())
            self.assertIsNone(llm.claude_client())
            self.assertIsNone(llm.build_client())

    def test_qwen_needs_a_key_or_an_explicit_endpoint(self):
        with env(QWEN_API_KEY="k"):
            self.assertIsNotNone(llm.qwen_client())
        with env(DASHSCOPE_API_KEY="k"):
            self.assertIsNotNone(llm.qwen_client())  # the name Alibaba uses for the same key
        with env(QWEN_BASE_URL="http://localhost:11434/v1"):
            self.assertIsNotNone(llm.qwen_client())  # a local endpoint needs no key
        with env(QWEN_MODEL="qwen-max"):
            self.assertIsNone(llm.qwen_client())  # a model name alone is not enough

    def test_order_and_names(self):
        with env(QWEN_API_KEY="q", ANTHROPIC_API_KEY="a"):
            client = llm.build_client()
            self.assertEqual(client.names, ["qwen", "claude"])
            self.assertEqual(client.describe(), "qwen, falling back to claude")
        with env(ANTHROPIC_API_KEY="a"):
            self.assertEqual(llm.build_client().names, ["claude"])
            self.assertEqual(llm.build_client().describe(), "claude")
        with env(QWEN_API_KEY="q"):
            self.assertEqual(llm.build_client().names, ["qwen"])

    def test_provider_choice_and_environment_default(self):
        both = dict(QWEN_API_KEY="q", ANTHROPIC_API_KEY="a")
        with env(**both):
            self.assertEqual(llm.build_client("claude").names, ["claude"])
            self.assertEqual(llm.build_client("qwen").names, ["qwen"])
            self.assertEqual(llm.build_client("AUTO").names, ["qwen", "claude"])
        with env(LLM_PROVIDER="claude", **both):
            self.assertEqual(llm.build_client().names, ["claude"])
            self.assertEqual(llm.build_client("qwen").names, ["qwen"])  # the argument beats the variable
        with env(ANTHROPIC_API_KEY="a"):
            self.assertIsNone(llm.build_client("qwen"))  # asked for Qwen only, and it has no key

    def test_unknown_provider(self):
        with env(QWEN_API_KEY="q"):
            with self.assertRaises(ValueError):
                llm.build_client("gpt")


class RequestShapeTests(unittest.TestCase):
    def capture(self, reply):
        seen = {}

        def post(url, headers, payload, timeout=90):
            seen.update(url=url, headers=headers, payload=payload)
            return reply

        return seen, mock.patch.object(llm, "_post_json", post)

    def test_qwen_defaults(self):
        seen, patch = self.capture({"choices": [{"message": {"content": '{"ok": 1}'}}]})
        with env(QWEN_API_KEY="secret-q"), patch:
            self.assertEqual(llm.qwen_client()("sys", "usr"), '{"ok": 1}')
        self.assertEqual(seen["url"], "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions")
        self.assertEqual(seen["headers"]["Authorization"], "Bearer secret-q")
        self.assertEqual(seen["payload"]["model"], "qwen-plus")
        self.assertEqual(seen["payload"]["messages"][0], {"role": "system", "content": "sys"})
        self.assertEqual(seen["payload"]["temperature"], 0)

    def test_qwen_overrides_and_keyless_local_endpoint(self):
        seen, patch = self.capture({"choices": [{"message": {"content": "{}"}}]})
        with env(QWEN_BASE_URL="http://localhost:11434/v1/", QWEN_MODEL="qwen2.5"), patch:
            llm.qwen_client()("s", "u")
        self.assertEqual(seen["url"], "http://localhost:11434/v1/chat/completions")
        self.assertEqual(seen["payload"]["model"], "qwen2.5")
        self.assertNotIn("Authorization", seen["headers"])

    def test_claude_request(self):
        seen, patch = self.capture({"content": [{"type": "text", "text": '{"a": 1}'}]})
        with env(ANTHROPIC_API_KEY="secret-a"), patch:
            self.assertEqual(llm.claude_client()("sys", "usr"), '{"a": 1}')
        self.assertEqual(seen["url"], "https://api.anthropic.com/v1/messages")
        self.assertEqual(seen["headers"]["x-api-key"], "secret-a")
        self.assertEqual(seen["payload"]["model"], "claude-sonnet-5-5")
        self.assertEqual(seen["payload"]["system"], "sys")

    def test_odd_responses_become_llm_errors(self):
        for reply, make in (({"nope": 1}, llm.qwen_client), ({"nope": 1}, llm.claude_client)):
            _, patch = self.capture(reply)
            with env(QWEN_API_KEY="q", ANTHROPIC_API_KEY="a"), patch:
                with self.assertRaises(LLMError):
                    make()("s", "u")


class FallbackTests(unittest.TestCase):
    def test_first_provider_wins_and_second_is_not_called(self):
        qwen, claude = fake('{"x": 1}'), fake('{"x": 2}')
        client = FallbackClient([("qwen", qwen), ("claude", claude)])
        self.assertEqual(client("s", "u"), '{"x": 1}')
        self.assertEqual((client.last_provider, qwen.calls, claude.calls), ("qwen", 1, 0))

    def test_failed_call_falls_back(self):
        qwen, claude = fake(error=LLMError("HTTP 401 bad key")), fake('{"x": 2}')
        client = FallbackClient([("qwen", qwen), ("claude", claude)])
        with self.assertLogs("campaign_to_video.llm", level="WARNING") as logs:
            self.assertEqual(client("s", "u"), '{"x": 2}')
        self.assertEqual(client.last_provider, "claude")
        self.assertTrue(any("qwen" in line and "401" in line for line in logs.output))

    def test_answer_without_json_falls_back(self):
        client = FallbackClient([("qwen", fake("Sure! Here is my answer.")), ("claude", fake('{"x": 2}'))])
        self.assertEqual(client("s", "u"), '{"x": 2}')
        self.assertEqual(client.last_provider, "claude")

    def test_failed_caller_check_falls_back(self):
        def check(text):
            if json.loads(text)["x"] != 2:
                raise LLMError("x must be 2")

        client = FallbackClient([("qwen", fake('{"x": 1}')), ("claude", fake('{"x": 2}'))])
        self.assertEqual(client.ask("s", "u", check), '{"x": 2}')
        self.assertEqual(client.last_provider, "claude")

    def test_all_providers_failing_names_each_reason(self):
        client = FallbackClient([("qwen", fake(error=LLMError("timeout"))), ("claude", fake("no json here"))])
        with self.assertRaises(LLMError) as ctx:
            client("s", "u")
        message = str(ctx.exception)
        self.assertIn("qwen: timeout", message)
        self.assertIn("claude:", message)
        self.assertEqual(client.last_provider, "")

    def test_last_provider_follows_the_latest_call(self):
        qwen = fake(error=LLMError("down"))
        client = FallbackClient([("qwen", qwen), ("claude", fake('{"x": 1}'))])
        client("s", "u")
        self.assertEqual(client.last_provider, "claude")
        qwen.calls = 0
        client.providers[0] = ("qwen", fake('{"x": 3}'))
        client("s", "u")
        self.assertEqual(client.last_provider, "qwen")

    def test_ask_json_works_with_plain_functions(self):
        self.assertEqual(llm.ask_json(fake('{"x": 1}'), "s", "u"), '{"x": 1}')
        with self.assertRaises(LLMError):
            llm.ask_json(fake('{"x": 1}'), "s", "u", lambda text: (_ for _ in ()).throw(LLMError("no")))


def spec(**kw):
    base = dict(name="Example Show", allowed_formats=["clipping"], min_len=10.0, max_len=60.0)
    base.update(kw)
    return CampaignSpec(**base)


class PlanThroughTheChainTests(unittest.TestCase):
    def test_qwen_plan_is_used_and_recorded(self):
        client = FallbackClient([("qwen", fake(GOOD_PLAN)), ("claude", fake(GOOD_PLAN))])
        p = plan.llm_plan(spec(), "official_clip", SEGMENTS, 20.0, client)
        self.assertEqual((p.source, p.llm_provider), ("llm", "qwen"))
        self.assertEqual(p.hook_text, "He lost five million")

    def test_unusable_qwen_window_falls_back_to_claude(self):
        too_short = '{"start": 0, "end": 3, "hook_text": "x"}'  # brief needs at least 10 seconds
        client = FallbackClient([("qwen", fake(too_short)), ("claude", fake(GOOD_PLAN))])
        p = plan.llm_plan(spec(), "official_clip", SEGMENTS, 20.0, client)
        self.assertEqual((p.source, p.llm_provider), ("llm", "claude"))

    def test_plan_beyond_the_footage_falls_back(self):
        beyond = '{"start": 5, "end": 90, "hook_text": "x"}'
        client = FallbackClient([("qwen", fake(beyond)), ("claude", fake(GOOD_PLAN))])
        self.assertEqual(plan.llm_plan(spec(), "official_clip", SEGMENTS, 20.0, client).llm_provider, "claude")

    def test_missing_fields_fall_back(self):
        client = FallbackClient([("qwen", fake('{"start": 0, "end": 18}')), ("claude", fake(GOOD_PLAN))])
        self.assertEqual(plan.llm_plan(spec(), "official_clip", SEGMENTS, 20.0, client).llm_provider, "claude")

    def test_every_provider_failing_gives_the_rule_based_plan(self):
        client = FallbackClient([("qwen", fake(error=LLMError("down"))), ("claude", fake(error=LLMError("down")))])
        p = plan.llm_plan(spec(), "official_clip", SEGMENTS, 20.0, client)
        self.assertEqual((p.source, p.llm_provider), ("deterministic", ""))
        self.assertTrue(any("LLM plan rejected" in n for n in p.notes))

    def test_a_plain_function_still_works(self):
        p = plan.llm_plan(spec(), "official_clip", SEGMENTS, 20.0, fake(GOOD_PLAN))
        self.assertEqual((p.source, p.llm_provider), ("llm", ""))  # no provider name to record


class ExtractionThroughTheChainTests(unittest.TestCase):
    RAW = {"id": "c", "name": "n", "description": "A brief with enough words to count as a brief.", "guidelines": "Clip it.", "docs": {}, "payout": {}}

    def test_fills_gaps_with_the_first_provider(self):
        base = extract.extract_heuristic(self.RAW)
        client = FallbackClient([("qwen", fake('{"max_len": 45, "banned_words": ["Apple"]}')), ("claude", fake("{}"))])
        filled = extract.llm_fill(base, self.RAW, client)
        self.assertEqual((filled.max_len, filled.banned_words, client.last_provider), (45, ["Apple"], "qwen"))

    def test_falls_back_when_qwen_answers_badly(self):
        base = extract.extract_heuristic(self.RAW)
        client = FallbackClient([("qwen", fake("I cannot help")), ("claude", fake('{"max_len": 30}'))])
        self.assertEqual(extract.llm_fill(base, self.RAW, client).max_len, 30)
        self.assertEqual(client.last_provider, "claude")

    def test_all_failing_keeps_the_rule_based_result(self):
        base = extract.extract_heuristic(self.RAW)
        before = base.to_dict()
        client = FallbackClient([("qwen", fake(error=LLMError("a"))), ("claude", fake(error=LLMError("b")))])
        self.assertEqual(extract.llm_fill(base, self.RAW, client).to_dict(), before)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are required")
class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tmp = Path(self.tmp.name)
        detail = {
            "id": CID, "name": "Example Show",
            "description": "Clip the best moments from the official footage into short vertical clips for social media. Keep every clip positive and easy to follow.",
            "configuration": {
                "content": {"contentTypes": [{"name": "Clipping"}], "guidelines": "Caption must include #Show. Minimum 5 seconds."},
                "referenceMaterial": [{"mediaType": "external", "url": "https://drive.google.com/drive/folders/abc"}],
                "payoutModel": [{"platform": "tiktok", "rate": 100, "minPayout": 100, "maxPayout": 1000}],
            },
        }
        queries = [{"queryKey": ["campaigns", "detail", CID], "state": {"data": detail}}]
        flight = '0:{"state":{"queries":' + json.dumps(queries) + "}}"
        self.page = tmp / "page.html"
        self.page.write_text("<script>self.__next_f.push([1," + json.dumps(flight) + "])</script>", encoding="utf-8")
        self.video = tmp / "src.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x305030:s=1080x1920:r=30:d=8",
             "-f", "lavfi", "-i", "sine=frequency=300:duration=8", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(self.video)],
            check=True,
        )
        transcript = tmp / "t.json"
        transcript.write_text(json.dumps({"segments": [{"start": 0, "end": 8, "text": "The biggest mistake cost five million dollars today."}]}))
        self.transcript = transcript

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, name, *extra):
        tmp = Path(self.tmp.name)
        args = cli._parser().parse_args(
            ["make-video", f"https://example.com/c/campaigns/{CID}", "--html", str(self.page), "--footage", str(self.video),
             "--transcript", str(self.transcript), "--cache", str(tmp / "cache"), "--out", str(tmp / name),
             "--layout", "crop", "--retention", "off", "--reach", "off", *extra]
        )
        code = cli.make_video(args)
        plan_path = tmp / name / CID / "plan.json"
        return code, json.loads(plan_path.read_text()) if plan_path.exists() else None

    def test_no_keys_warns_and_uses_rule_based_steps(self):
        with env(), self.assertLogs("campaign_to_video", level="WARNING") as logs:
            code, plan_json = self.run_cli("none", "--llm")
        self.assertEqual(code, 0)
        self.assertEqual(plan_json["source"], "deterministic")
        self.assertTrue(any("no API key found" in line and "QWEN_API_KEY" in line for line in logs.output))

    def test_qwen_answers_first(self):
        client = FallbackClient([("qwen", fake(SHORT_PLAN)), ("claude", fake(SHORT_PLAN))])
        with mock.patch.object(cli, "build_client", return_value=client):
            code, plan_json = self.run_cli("qwen", "--llm")
        self.assertEqual(code, 0)
        self.assertEqual((plan_json["source"], plan_json["llm_provider"]), ("llm", "qwen"))

    def test_claude_takes_over_when_qwen_fails(self):
        client = FallbackClient([("qwen", fake(error=LLMError("HTTP 401"))), ("claude", fake(SHORT_PLAN))])
        with mock.patch.object(cli, "build_client", return_value=client), self.assertLogs("campaign_to_video", level="INFO") as logs:
            code, plan_json = self.run_cli("claude", "--llm")
        self.assertEqual(code, 0)
        self.assertEqual(plan_json["llm_provider"], "claude")
        self.assertTrue(any("plan written by claude" in line for line in logs.output))

    def test_everything_failing_still_produces_a_video(self):
        client = FallbackClient([("qwen", fake(error=LLMError("a"))), ("claude", fake(error=LLMError("b")))])
        with mock.patch.object(cli, "build_client", return_value=client), self.assertLogs("campaign_to_video", level="WARNING") as logs:
            code, plan_json = self.run_cli("fail", "--llm")
        self.assertEqual(code, 0)
        self.assertEqual(plan_json["source"], "deterministic")
        self.assertTrue(any("no LLM answer was usable" in line for line in logs.output))

    def test_provider_flag_reaches_the_builder(self):
        with mock.patch.object(cli, "build_client", return_value=None) as builder, self.assertLogs("campaign_to_video", level="WARNING"):
            self.run_cli("flag", "--llm", "--llm-provider", "claude")
        builder.assert_called_once_with("claude")

    def test_unknown_provider_from_the_environment_is_an_error(self):
        with env(LLM_PROVIDER="gpt", QWEN_API_KEY="q"), self.assertLogs("campaign_to_video", level="ERROR") as logs:
            code, _ = self.run_cli("bad", "--llm")
        self.assertEqual(code, 2)
        self.assertTrue(any("unknown LLM provider" in line for line in logs.output))

    def test_without_the_llm_flag_nothing_is_called(self):
        with mock.patch.object(cli, "build_client", side_effect=AssertionError("must not be called")):
            code, plan_json = self.run_cli("off")
        self.assertEqual((code, plan_json["source"]), (0, "deterministic"))


if __name__ == "__main__":
    unittest.main()
