import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import extract, plan, qa, reach  # noqa: E402
from campaign_to_video.models import CampaignSpec, Segment, VideoPlan  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
CID = "11111111-2222-3333-4444-555555555555"


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def cnpl(**kw):
    base = dict(
        name="Clip Pro Pickleball: CNPL Rallies & Highlights",
        categories=["Sports Highlights"],
        allowed_formats=["clipping"],
        required_hashtags=["#CNPLclips"],
        platforms=["tiktok", "instagram", "youtube"],
    )
    base.update(kw)
    return CampaignSpec(**base)


class RegionTests(unittest.TestCase):
    def test_brief_audience_lines(self):
        self.assertEqual(reach.extract_regions("At least 50% of your audience must be in Canada and the US"), ["CA", "US"])
        self.assertEqual(reach.extract_regions("40%+ T1 AUDIENCE (US,UK,CA,AUS)"), ["US", "UK", "CA", "AU"])
        self.assertEqual(reach.extract_regions("Preferred US or Tier 1 Audience"), ["US"])
        self.assertEqual(reach.extract_regions("Viewers in Germany and the United Kingdom"), ["UK", "DE"])

    def test_lines_without_audience_words_are_ignored(self):
        self.assertEqual(reach.extract_regions("Premiere angle: @abelspost (Instagram) in the US"), [])
        self.assertEqual(reach.extract_regions("Please tell us what you think"), [])  # lower-case "us" is not a country

    def test_defaults_override_and_unknown_codes(self):
        self.assertEqual(reach.target_regions(CampaignSpec()), ["US", "UK", "CA", "AU"])
        self.assertEqual(reach.target_regions(CampaignSpec(target_regions=["CA"])), ["CA"])
        self.assertEqual(reach.target_regions(CampaignSpec(target_regions=["CA"]), ["us", "xx", "UK"]), ["US", "UK"])

    def test_extraction_reaches_the_spec(self):
        raw = {"id": "c", "name": "n", "description": "A sports league brief with enough words to count.", "guidelines": "8. At least 50% of your audience must be in Canada and the US.", "docs": {}, "payout": {}, "categories": ["Sports Highlights"]}
        spec = extract.extract_heuristic(raw)
        self.assertEqual(spec.target_regions, ["CA", "US"])
        self.assertEqual(spec.categories, ["Sports Highlights"])
        self.assertIn("sports league", spec.description)


class HashtagTests(unittest.TestCase):
    def test_cnpl_gets_subject_niche_and_broad_tags(self):
        result = reach.plan_hashtags(cnpl(), "CNPL")
        self.assertEqual(result["extra"], ["#CNPL", "#pickleball", "#sports"])
        self.assertEqual(result["required"], ["#CNPLclips"])

    def test_budget_counts_required_tags(self):
        spec = cnpl(disclosure=["#Ad"], required_hashtags=["#A", "#B"])
        self.assertEqual(len(reach.plan_hashtags(spec, "CNPL")["extra"]), 2)  # 3 required of 5: room for two
        spec = cnpl(disclosure=["#Ad"], required_hashtags=["#A", "#B", "#C", "#D", "#E"])
        result = reach.plan_hashtags(spec, "CNPL")
        self.assertEqual(result["extra"], [])
        self.assertIn("already requires", result["reason"])

    def test_one_slot_left_takes_the_most_specific_tag(self):
        spec = cnpl(disclosure=["#Ad"], required_hashtags=["#A", "#B", "#C"])
        self.assertEqual(reach.plan_hashtags(spec, "CNPL")["extra"], ["#CNPL"])

    def test_brief_that_allows_only_the_disclosure_tag(self):
        result = reach.plan_hashtags(cnpl(no_other_hashtags=True, disclosure=["#Ad"]), "CNPL")
        self.assertEqual(result["extra"], [])
        self.assertIn("only the disclosure", result["reason"])

    def test_banned_duplicate_and_spam_tags_are_never_added(self):
        spec = cnpl(banned_words=["#sports", "#CNPL"], required_hashtags=["#CNPLclips", "#Pickleball"])
        result = reach.plan_hashtags(spec, "CNPL")
        lowered = [t.lower() for t in result["extra"]]
        self.assertNotIn("#sports", lowered)
        self.assertNotIn("#cnpl", lowered)
        self.assertNotIn("#pickleball", lowered)  # the brief already requires it, in any case
        self.assertTrue(set(lowered).isdisjoint(reach.SPAM_TAGS))

    def test_niche_rules_by_context(self):
        music = reach.plan_hashtags(CampaignSpec(name="Ordley - Everything I Don't Know", categories=["Music"], allowed_formats=["sound"]), "Ordley")
        self.assertIn("#music", music["extra"])
        self.assertIn("#newmusic", music["extra"])
        gaming = reach.plan_hashtags(CampaignSpec(name="Gameful", categories=["Roblox"]), "Gameful")
        self.assertIn("#roblox", gaming["extra"])
        unknown = reach.plan_hashtags(CampaignSpec(name="Zzz", categories=["Misc"]), "")
        self.assertEqual(unknown["extra"], [])
        self.assertIn("no relevant", unknown["reason"])

    def test_patterns_do_not_match_inside_other_words(self):
        spec = CampaignSpec(
            name="Boxabl Official Clipping",
            description="Clip approved footage, including factory tours, home walkthroughs, product demos and celebrity collaborations. We adjust the brief weekly.",
            categories=["Business"],
        )
        extras = reach.plan_hashtags(spec, "Boxabl")["extra"]
        self.assertNotIn("#edm", extras)  # "dj" sits inside "adjust" and "nye" inside nothing relevant
        self.assertIn("#business", extras)

    def test_games_in_a_show_name_is_not_gaming(self):
        spec = CampaignSpec(name="Beast Games", categories=["Reality TV"])
        extras = reach.plan_hashtags(spec, "Beast Games")["extra"]
        self.assertNotIn("#gaming", extras)
        self.assertIn("#tvshows", extras)
        self.assertIn("#entertainment", extras)
        self.assertIn("#gaming", reach.plan_hashtags(CampaignSpec(name="Cool Gameplay Clips", categories=["Gaming"]), "")["extra"])

    def test_accented_letters_are_folded_not_dropped(self):
        self.assertEqual(reach.subject_tag("Sophia Galaté"), "#SophiaGalate")
        self.assertEqual(reach.subject_tag("Beyoncé Knowles"), "#BeyonceKnowles")
        self.assertEqual(reach.ascii_fold("Zoë Müller ñ"), "Zoe Muller n")

    def test_subject_tag_limits(self):
        self.assertEqual(reach.subject_tag("Beast Games"), "#BeastGames")
        self.assertEqual(reach.subject_tag("Countdown NYE '26"), "#CountdownNYE26")
        self.assertEqual(reach.subject_tag("AB"), "")
        self.assertEqual(reach.subject_tag("A very long campaign subject name"), "")


class SubjectFallbackTests(unittest.TestCase):
    def test_empty_name_uses_the_partner_tag(self):
        spec = CampaignSpec(name="Basic Clipping", disclosure=["#forgeguipartner"])
        self.assertEqual(plan.subject_from_spec(spec), "Forgegui")
        self.assertEqual(plan.subject_from_spec(CampaignSpec(name="Basic Clipping")), "")

    def test_good_names_are_unchanged(self):
        self.assertEqual(plan.subject_from_spec(CampaignSpec(name="Beast Games", disclosure=["#PrimePartner"])), "Beast Games")


class PostingWindowTests(unittest.TestCase):
    def test_new_york_weekday_then_weekend(self):
        # Thursday 2026-12-17 20:00 UTC is 15:00 in New York: today's 18:00 is still ahead.
        slots = reach.next_slots(utc(2026, 12, 17, 20, 0), "America/New_York")
        self.assertEqual([s["weekday"] for s in slots], ["Thursday", "Friday", "Saturday"])
        self.assertEqual(slots[0]["local"], "2026-12-17 18:00")
        self.assertEqual(slots[0]["utc"], "2026-12-17 23:00Z")
        self.assertEqual(slots[2]["local"], "2026-12-19 11:00")  # weekend: late morning

    def test_past_slot_today_moves_to_tomorrow(self):
        slots = reach.next_slots(utc(2026, 12, 18, 3, 0), "America/New_York")  # Thursday 22:00 in New York
        self.assertEqual(slots[0]["local"], "2026-12-18 18:00")
        self.assertEqual(slots[0]["weekday"], "Friday")

    def test_daylight_saving_is_handled(self):
        winter = reach.next_slots(utc(2026, 1, 12, 0, 0), "Europe/London")[0]
        summer = reach.next_slots(utc(2026, 7, 13, 0, 0), "Europe/London")[0]
        self.assertEqual(winter["utc"].split()[1], "18:00Z")
        self.assertEqual(summer["utc"].split()[1], "17:00Z")

    def test_sydney_is_ahead_of_utc(self):
        slots = reach.next_slots(utc(2026, 12, 17, 20, 0), "Australia/Sydney")  # Friday 07:00 in Sydney
        self.assertEqual(slots[0]["local"], "2026-12-18 18:00")
        self.assertEqual(slots[0]["utc"], "2026-12-18 07:00Z")

    def test_unknown_zone_gives_no_slots(self):
        self.assertEqual(reach.next_slots(utc(2026, 12, 17, 20, 0), "Mars/Base"), [])

    def test_windows_cover_every_zone_of_a_region(self):
        windows = reach.posting_windows(["US", "UK"], utc(2026, 12, 17, 20, 0))
        self.assertEqual([w["label"] for w in windows], ["US East", "US West", "UK"])
        self.assertTrue(all(len(w["slots"]) == 3 for w in windows))


class ReachPlanTests(unittest.TestCase):
    def test_plan_shape_and_honesty(self):
        spec = cnpl(target_regions=["CA", "US"], tier1_percent=50.0)
        result = reach.build_reach_plan(spec, "CNPL", utc(2026, 12, 17, 20, 0))
        self.assertEqual(result["regions"], ["CA", "US"])
        self.assertEqual(result["regions_source"], "named by the brief")
        self.assertEqual(result["caption_language"], "en")
        self.assertIn("Not measured", result["basis"])
        self.assertTrue(any("50%" in n for n in result["notes"]))
        self.assertEqual(result["hashtags"]["extra"], ["#CNPL", "#pickleball", "#sports"])
        json.dumps(result)  # must be serialisable

    def test_default_regions_and_override(self):
        base = reach.build_reach_plan(CampaignSpec(), "", utc(2026, 12, 17, 20, 0))
        self.assertEqual(base["regions"], ["US", "UK", "CA", "AU"])
        self.assertEqual(base["regions_source"], "default Tier 1 markets")
        forced = reach.build_reach_plan(cnpl(target_regions=["CA"]), "", utc(2026, 12, 17, 20, 0), regions=["UK"])
        self.assertEqual(forced["regions"], ["UK"])
        self.assertEqual(forced["regions_source"], "default Tier 1 markets")


class CaptionPlacementTests(unittest.TestCase):
    EXTRAS = ["#CNPL", "#pickleball"]

    def spec(self, **kw):
        base = dict(name="x", disclosure=["#Ad"], required_hashtags=["#Req"], tags=["brand"])
        base.update(kw)
        return CampaignSpec(**base)

    def test_default_order(self):
        self.assertEqual(plan.build_caption(self.spec(), "Body", self.EXTRAS).split("\n")[-1], "#Ad #Req #CNPL #pickleball @brand")

    def test_hashtags_last_keeps_required_tags_final(self):
        lines = plan.build_caption(self.spec(hashtags_last=True), "Body", self.EXTRAS).split("\n")
        self.assertEqual(lines[-1], "#CNPL #pickleball #Ad #Req")

    def test_disclosure_own_line(self):
        lines = plan.build_caption(self.spec(disclosure_own_line=True), "Body", self.EXTRAS).split("\n")
        self.assertEqual(lines[-2:], ["#Ad", "#Req #CNPL #pickleball"])

    def test_no_other_hashtags_drops_extras(self):
        caption = plan.build_caption(self.spec(no_other_hashtags=True), "Body", self.EXTRAS)
        self.assertNotIn("#CNPL", caption)
        self.assertNotIn("#Req", caption)

    def test_duplicates_are_not_repeated(self):
        caption = plan.build_caption(self.spec(), "Body", ["#req", "#New"])
        self.assertEqual(caption.lower().count("#req"), 1)

    def test_plan_records_extras_and_respects_brief_rules(self):
        p = plan.deterministic_plan(self.spec(), "official_clip", [Segment(0, 20, "Something worth saying out loud today.")], 20.0, extras=self.EXTRAS)
        self.assertEqual(p.extra_hashtags, self.EXTRAS)
        blocked = plan.deterministic_plan(self.spec(no_other_hashtags=True), "official_clip", [], 20.0, extras=self.EXTRAS)
        self.assertEqual(blocked.extra_hashtags, [])


class BudgetCheckTests(unittest.TestCase):
    INFO = {"width": 1080, "height": 1920, "duration": 20}

    def result(self, caption, extras=("#a",), **spec_kw):
        p = VideoPlan(hook_text="H", caption=caption, extra_hashtags=list(extras))
        return {c.name: c for c in qa.run_checks(CampaignSpec(**spec_kw), p, self.INFO)}.get("hashtag_budget")

    def test_within_budget(self):
        self.assertTrue(self.result("x #a #b #c #d #e").ok)

    def test_over_budget_fails(self):
        self.assertFalse(self.result("x #a #b #c #d #e #f").ok)

    def test_brief_may_require_more_than_the_default(self):
        spec = dict(required_hashtags=["#1a", "#2a", "#3a", "#4a", "#5a", "#6a"])
        six = "x #1a #2a #3a #4a #5a #6a"
        self.assertTrue(self.result(six, extras=("#1a",), **spec).ok)  # six tags, limit follows the six required
        self.assertFalse(self.result(six + " #extra", extras=("#extra",), **spec).ok)  # a seventh breaks it
        self.assertIsNone(self.result("x #a", extras=()))  # no extras, no check


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are required")
class CliTests(unittest.TestCase):
    def test_end_to_end_writes_reach_plan_and_adds_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            detail = {
                "id": CID, "name": "Clip Pro Pickleball: CNPL Rallies & Highlights",
                "description": "Clip official match footage into short vertical clips. Keep every clip positive and easy to follow for new viewers.",
                "configuration": {
                    "content": {
                        "contentCategories": [{"name": "Sports Highlights"}],
                        "contentTypes": [{"name": "Clipping"}],
                        "guidelines": "1. Every post must include #CNPLclips in the caption.\n8. At least 50% of your audience must be in Canada and the US.\nMinimum 3 seconds.",
                    },
                    "referenceMaterial": [{"mediaType": "external", "url": "https://drive.google.com/drive/folders/abc"}],
                    "payoutModel": [{"platform": "tiktok", "rate": 100, "minPayout": 100, "maxPayout": 1000}],
                },
            }
            queries = [{"queryKey": ["campaigns", "detail", CID], "state": {"data": detail}}]
            flight = '0:{"state":{"queries":' + json.dumps(queries) + "}}"
            page = tmp_path / "page.html"
            page.write_text("<script>self.__next_f.push([1," + json.dumps(flight) + "])</script>", encoding="utf-8")
            video = tmp_path / "src.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x305030:s=1080x1920:r=30:d=6",
                 "-f", "lavfi", "-i", "sine=frequency=300:duration=6", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video)],
                check=True,
            )
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))

            def run(out, *extra):
                return subprocess.run(
                    [sys.executable, "-m", "campaign_to_video", "make-video", f"https://example.com/c/campaigns/{CID}",
                     "--html", str(page), "--footage", str(video), "--cache", str(tmp_path / "cache"),
                     "--out", str(tmp_path / out), "--layout", "crop", "--retention", "off", *extra],
                    capture_output=True, text=True, env=env,
                )

            on = run("on")
            self.assertEqual(on.returncode, 0, on.stderr)
            folder = tmp_path / "on" / CID
            reach_plan = json.loads((folder / "reach.json").read_text())
            plan_json = json.loads((folder / "plan.json").read_text())
            caption = (folder / "caption.txt").read_text()
            self.assertEqual(reach_plan["regions"], ["CA", "US"])
            self.assertEqual(plan_json["extra_hashtags"], ["#CNPL", "#pickleball", "#sports"])
            self.assertIn("#CNPLclips #CNPL #pickleball #sports", caption)
            report = json.loads((folder / "qa.json").read_text())
            self.assertTrue(report["passed"])
            self.assertIn("hashtag_budget", {c["name"] for c in report["checks"]})

            off = run("off", "--reach", "off")
            self.assertEqual(off.returncode, 0, off.stderr)
            self.assertFalse((tmp_path / "off" / CID / "reach.json").exists())
            self.assertEqual((tmp_path / "off" / CID / "caption.txt").read_text().count("#"), 1)

            forced = run("forced", "--regions", "UK,AU", "--max-hashtags", "3")
            self.assertEqual(forced.returncode, 0, forced.stderr)
            forced_plan = json.loads((tmp_path / "forced" / CID / "reach.json").read_text())
            self.assertEqual(forced_plan["regions"], ["UK", "AU"])
            self.assertEqual(len(forced_plan["hashtags"]["extra"]), 2)  # budget 3 minus the one required tag


if __name__ == "__main__":
    unittest.main()
