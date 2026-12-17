"""The user's own Content Rewards session, kept so the tool can read the full brief.

Without a session the site hides a campaign's reference documents and most of its rules. The
session is a cookie the user copies once from their browser. It is read from the environment or a
private file, sent only to contentrewards.com, and never printed or logged.
"""

from __future__ import annotations

import logging
import os
import re
import stat
from pathlib import Path
from typing import Mapping, Optional

log = logging.getLogger(__name__)

ENV_VAR = "CONTENT_REWARDS_COOKIE"
DEFAULT_COOKIE_FILE = Path.home() / ".config" / "campaign-to-video" / "cookie"


class AuthError(Exception):
    """Raised when a cookie is unusable."""


def clean_cookie(value: str) -> str:
    """Accept what a browser shows: an optional 'Cookie:' prefix, stray spaces or line breaks."""
    text = re.sub(r"^\s*cookie\s*:\s*", "", value.strip(), flags=re.I)
    text = re.sub(r"\s*[\r\n]+\s*", "", text).strip()
    if not text or "=" not in text:
        raise AuthError("that does not look like a cookie: expected name=value pairs")
    if any(ord(c) < 32 or ord(c) == 127 for c in text):
        raise AuthError("the cookie contains control characters")
    return text


def load_cookie(path: Optional[Path] = None, env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The saved session: the environment variable first, then the cookie file. None when neither exists."""
    environ = os.environ if env is None else env
    from_env = environ.get(ENV_VAR)
    if from_env and from_env.strip():
        return clean_cookie(from_env)
    target = path or DEFAULT_COOKIE_FILE
    if not target.is_file():
        return None
    mode = target.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        log.warning("%s is readable by other users; run: chmod 600 %s", target, target)
    try:
        return clean_cookie(target.read_text(encoding="utf-8"))
    except (OSError, AuthError) as exc:
        raise AuthError(f"cannot use the cookie file {target}: {exc}") from exc


def save_cookie(value: str, path: Optional[Path] = None) -> Path:
    """Write the cookie to a file only the owner can read."""
    target = path or DEFAULT_COOKIE_FILE
    cleaned = clean_cookie(value)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(target.parent, 0o700)
    fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(cleaned + "\n")
    os.chmod(target, 0o600)
    return target
