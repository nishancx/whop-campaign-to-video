import contextlib
import io
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import agent, cli, download, sourcing  # noqa: E402

BLOCKED = "ERROR: Sign in to confirm you're not a bot"
CMD = ["yt-dlp", "--dump-json", "https://youtu.be/x"]


class LoginTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(download.LOGIN_ENV, None)

    def test_off_unless_turned_on(self):
        self.assertIsNone(download.with_login(CMD, BLOCKED))

    def test_used_only_after_youtube_refuses_and_only_once(self):
        download.set_login("chrome")
        self.assertIsNone(download.with_login(CMD, "some other error"))
        with self.assertLogs("campaign_to_video.download", level="WARNING"):
            retry = download.with_login(CMD, BLOCKED)
        self.assertEqual(retry[-1], CMD[-1])
        self.assertEqual(retry[retry.index("--cookies-from-browser") + 1], "chrome")
        self.assertNotIn("--cookies", retry)  # never written to a file
        self.assertIsNone(download.with_login(retry, BLOCKED))

    def test_only_known_browsers(self):
        with self.assertRaises(ValueError):
            download.set_login("/etc/passwd")
        download.set_login("chrome:Profile 2")
        self.assertEqual(os.environ[download.LOGIN_ENV], "chrome:Profile 2")

    def test_the_search_runner_retries_with_the_login(self):
        download.set_login("chrome")
        calls = []

        def fake(cmd, **kw):
            calls.append(cmd)
            if "--cookies-from-browser" not in cmd:
                raise subprocess.CalledProcessError(1, cmd, stderr=BLOCKED)
            return mock.Mock(stdout="ok")

        with mock.patch.object(sourcing.subprocess, "run", fake), self.assertLogs("campaign_to_video.download", level="WARNING"):
            self.assertEqual(sourcing._run(CMD), "ok")
        self.assertEqual(len(calls), 2)

    def test_command_line(self):
        self.assertEqual(cli._parser().parse_args(["auto", "p", "--youtube-login", "chrome"]).youtube_login, "chrome")
        self.assertIsNone(cli._parser().parse_args(["auto", "p"]).youtube_login)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            agent.main(["https://x", "--youtube-login", "lynx"])


if __name__ == "__main__":
    unittest.main()
