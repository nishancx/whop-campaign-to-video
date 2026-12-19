"""Make a small model think before it decides.

Asked once for a plan, a local model takes the first thing that comes to mind. So the planning is a
conversation in rounds: what makes a clip grab attention, then 3 or 4 different choices, then each
choice on its own (moments, hook, weak points, a score), and only then the pick, with an improvement.
Every round is kept in ideas.json so you can see why it chose what it chose.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger("campaign_to_video.ideas")

CHOICES = 4

Ask = Callable[[str, Optional[Dict[str, Any]]], Any]  # (prompt, answer shape or None for free text) -> answer


class IdeasError(Exception):
    """Raised when the rounds give nothing usable."""


def _shape(**props: Any) -> Dict[str, Any]:
    return {"type": "object", "properties": props, "required": list(props)}


TEXT = {"type": "string"}
CHOICE = _shape(title=TEXT, kind={"type": "string", "enum": ["film", "TV series"]}, relationship=TEXT, opening_moment=TEXT, idea=TEXT)
CHOICES_SHAPE = _shape(choices={"type": "array", "items": CHOICE})
DEEP_SHAPE = _shape(story=TEXT, moments={"type": "array", "items": TEXT}, hook=TEXT, weakness=TEXT, score={"type": "integer"})
PICK_SHAPE = _shape(ranking={"type": "array", "items": {"type": "integer"}}, why=TEXT, improvement=TEXT)


def rounds(brief: str, ask: Ask, keep: Optional[Path] = None, report: Callable[[str, str], None] = lambda step, detail: None) -> Dict[str, Any]:
    """Run the rounds and return a plan. The titles come out best first."""
    record: Dict[str, Any] = {}

    def save() -> None:
        if keep:
            keep.parent.mkdir(parents=True, exist_ok=True)
            keep.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    report("ideas", "what makes a clip grab attention for this campaign")
    record["principles"] = str(ask(
        f"{brief}\n\nBefore choosing anything, think like an expert short-video editor. What makes a clip for THIS campaign stop someone "
        "scrolling in the first second, keep them to the end, and make them feel something? What would a lazy editor do that you must avoid? "
        "Answer in at most 10 short points.", None))[:2000]
    save()

    report("ideas", f"proposing {CHOICES} different choices")
    answer = ask(
        f"{brief}\n\nYOUR PRINCIPLES:\n{record['principles']}\n\nPropose {CHOICES} DIFFERENT choices. Each: a well-known English-language film or series, "
        "the two characters whose bond and loss tell the song's story, the single opening moment that grabs attention, and the idea. "
        "They must be really different from each other.", CHOICES_SHAPE)
    choices = [c for c in (answer or {}).get("choices", []) if isinstance(c, dict) and str(c.get("title") or "").strip()][:CHOICES]
    if len(choices) < 2:
        raise IdeasError("the model did not offer real choices")
    record["choices"] = choices
    save()

    for number, choice in enumerate(choices, 1):
        report("ideas", f"elaborating choice {number}: {choice['title']} ({choice.get('relationship')})")
        deep = ask(
            f"{brief}\n\nElaborate on this one choice, honestly:\n{json.dumps(choice, ensure_ascii=False)}\n\n"
            "Tell the story from happy to loss. List the real, well-known scenes that would be used (only ones you are sure exist). "
            "What is the first-second hook? What is weak about this choice (hard to find, unclear bond, seen too often)? Score it 1-10.", DEEP_SHAPE)
        choice["elaboration"] = deep or {}
        save()

    report("ideas", "picking the best")
    listing = "\n".join(f"{i}: {json.dumps(c, ensure_ascii=False)[:900]}" for i, c in enumerate(choices, 1))
    pick = ask(
        f"{brief}\n\nThe choices, elaborated:\n{listing}\n\nRank them best first by how strongly they would grab and move a viewer with footage "
        "that really exists. Say why the winner wins and one improvement to it. Do not be swayed by your own earlier scores alone.", PICK_SHAPE) or {}
    order = list(dict.fromkeys(i for i in pick.get("ranking", []) if isinstance(i, int) and 1 <= i <= len(choices)))
    order += [i for i in range(1, len(choices) + 1) if i not in order]
    record["pick"] = {"ranking": order, "why": str(pick.get("why") or "")[:600], "improvement": str(pick.get("improvement") or "")[:600]}
    save()
    best = choices[order[0] - 1]
    report("ideas", f"chose {best['title']} ({best.get('relationship')}): {record['pick']['why'][:120]}")
    return {
        "montage": "on",
        "titles": [{"title": c.get("title"), "kind": c.get("kind"), "relationship": c.get("relationship", "")} for c in (choices[i - 1] for i in order)],
        "queries": [],
    }
