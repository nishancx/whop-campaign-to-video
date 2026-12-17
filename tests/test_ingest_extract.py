import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import extract, ingest  # noqa: E402
from campaign_to_video.llm import LLMError, parse_json_object  # noqa: E402

CAMPAIGN_ID = "11111111-2222-3333-4444-555555555555"

DETAIL = {
    "id": CAMPAIGN_ID,
    "name": "Example Phone Clipping",
    "description": "Own text hook in the first 2 seconds. Caption: model name + #Ad #ExploreExample",
    "configuration": {
        "content": {
            "contentTypes": [{"name": "Clipping"}],
            "contentCategories": [{"name": "Technology"}],
            "guidelines": (
                "Caption must say “Example One” or “Example Two”\n"
                "Caption must include #Ad, #ExploreExample\n"
                "At least 15 seconds long\nTag @examplebrand\nNever say “Banana”"
            ),
        },
        "referenceMaterial": [
            {"mediaType": "external", "url": "https://drive.google.com/drive/folders/abc123"},
            {"mediaType": "external", "url": "https://docs.google.com/document/d/DOC_ID_1/edit"},
        ],
        "payoutModel": [{"platform": "tiktok", "rate": 200, "minPayout": 200, "maxPayout": 50000}],
    },
}


def make_page(detail):
    queries = [{"queryKey": ["campaigns", "detail", CAMPAIGN_ID], "state": {"data": detail}}]
    flight = '0:{"state":{"queries":' + json.dumps(queries) + "}}"
    return "<html><script>self.__next_f.push([1," + json.dumps(flight) + "])</script></html>"


class IngestTests(unittest.TestCase):
    def test_campaign_id_from_url(self):
        url = f"https://example.com/c/campaigns/{CAMPAIGN_ID}?group=1"
        self.assertEqual(ingest.campaign_id_from_url(url), CAMPAIGN_ID)
        with self.assertRaises(ingest.IngestError):
            ingest.campaign_id_from_url("https://example.com/none")

    def test_find_campaign_and_normalise(self):
        raw = ingest.normalise_campaign(ingest.find_campaign(make_page(DETAIL)), "u")
        self.assertEqual(raw["id"], CAMPAIGN_ID)
        self.assertEqual(raw["payout"]["cpm"], 2.0)
        self.assertEqual(raw["payout"]["max"], 500.0)
        self.assertEqual(len(raw["references"]), 2)

    def test_zero_rate_entries_and_rule_links(self):
        detail = json.loads(json.dumps(DETAIL))
        cfg = detail["configuration"]
        cfg["payoutModel"] = [
            {"platform": "tiktok", "rate": 0, "minPayout": 100, "maxPayout": 25000},
            {"platform": "instagram", "rate": 100, "minPayout": 100, "maxPayout": 25000},
        ]
        cfg["rules"] = {"source": {"links": ["https://drive.google.com/drive/folders/rule-link"]}}
        raw = ingest.normalise_campaign(detail)
        self.assertEqual(raw["payout"]["cpm"], 1.0)
        self.assertEqual(raw["payout"]["max"], 250.0)
        self.assertIn("https://drive.google.com/drive/folders/rule-link", raw["references"])

    def test_missing_cache_raises(self):
        with self.assertRaises(ingest.IngestError):
            ingest.find_campaign("<html>nothing</html>")

    def test_doc_text_url(self):
        self.assertEqual(
            ingest.doc_text_url("https://docs.google.com/document/d/ABC-1/edit?tab=t.0"),
            "https://docs.google.com/document/d/ABC-1/mobilebasic",
        )
        self.assertIsNone(ingest.doc_text_url("https://drive.google.com/drive/folders/x"))

    def test_html_to_text_skips_scripts(self):
        text = ingest.html_to_text("<div>Hello</div><script>var x=1</script><p>World</p>")
        self.assertIn("Hello", text)
        self.assertNotIn("var x", text)

    def test_ingest_fetches_docs_and_caches(self):
        calls = []

        def fake_fetch(url):
            calls.append(url)
            return "<p>Doc says hook in the first 2 seconds.</p>"

        with tempfile.TemporaryDirectory() as tmp:
            raw = ingest.ingest(
                f"https://example.com/c/campaigns/{CAMPAIGN_ID}",
                Path(tmp),
                html=make_page(DETAIL),
                fetcher=fake_fetch,
            )
            self.assertTrue((Path(tmp) / CAMPAIGN_ID / "raw.json").exists())
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].endswith("/mobilebasic"))
        self.assertEqual(len(raw["docs"]), 1)


class ReferenceResolutionTests(unittest.TestCase):
    LONG = "Caption must include #Ad\nAt least 12 seconds long\nCafé rule: tag @brand"

    def page(self, guidelines_value):
        detail = json.loads(json.dumps(DETAIL))
        detail["configuration"]["content"]["guidelines"] = guidelines_value
        detail["configuration"]["referenceMaterial"] = []
        queries = [{"queryKey": ["campaigns", "detail", CAMPAIGN_ID], "state": {"data": detail}}]
        main = '0:{"state":{"queries":' + json.dumps(queries) + "}}"
        size = format(len(self.LONG.encode("utf-8")), "x")
        chunk = f"\n9f:T{size},{self.LONG}\n"
        return "<script>self.__next_f.push([1," + json.dumps(main + chunk) + "])</script>"

    def test_text_chunks_use_byte_length(self):
        flight = f"1:T{format(len(self.LONG.encode('utf-8')), 'x')},{self.LONG}\n2:Tx,"
        chunks = ingest.text_chunks("\n" + flight)
        self.assertEqual(chunks["1"], self.LONG)  # the accented letter is two bytes long

    def test_reference_in_guidelines_is_resolved(self):
        data = ingest.find_campaign(self.page("$9f"))
        self.assertEqual(data["configuration"]["content"]["guidelines"], self.LONG)

    def test_unknown_reference_and_plain_text_are_left_alone(self):
        data = ingest.find_campaign(self.page("$ab"))
        self.assertEqual(data["configuration"]["content"]["guidelines"], "$ab")
        data = ingest.find_campaign(self.page("Price is $9f today"))
        self.assertEqual(data["configuration"]["content"]["guidelines"], "Price is $9f today")

    def test_resolved_text_feeds_extraction(self):
        raw = ingest.normalise_campaign(ingest.find_campaign(self.page("$9f")))
        spec = extract.extract_heuristic(raw)
        self.assertEqual(spec.min_len, 12.0)
        self.assertIn("#Ad", spec.disclosure)


class ExtractTests(unittest.TestCase):
    def setUp(self):
        self.raw = ingest.normalise_campaign(DETAIL)
        self.spec = extract.extract_heuristic(self.raw)

    def test_core_fields(self):
        self.assertEqual(self.spec.cpm, 2.0)
        self.assertEqual(self.spec.min_len, 15.0)
        self.assertIn("#Ad", self.spec.disclosure)
        self.assertIn("#ExploreExample", self.spec.required_hashtags)
        self.assertIn("examplebrand", self.spec.tags)
        self.assertEqual(self.spec.allowed_formats, ["clipping"])

    def test_required_text_and_footage(self):
        self.assertIn("Example One", self.spec.required_text)
        self.assertTrue(any("drive.google.com" in u for u in self.spec.footage_links))

    def test_footage_links_deduped_by_path(self):
        raw = dict(
            self.raw,
            references=["https://drive.google.com/drive/folders/abc?usp=sharing"],
            guidelines="Folder: https://drive.google.com/drive/folders/abc",
        )
        self.assertEqual(len(extract.extract_heuristic(raw).footage_links), 1)

    def test_hook_rules(self):
        self.assertTrue(any("first 2 seconds" in h for h in self.spec.hook_rules))

    def test_ai_policy_banned(self):
        raw = dict(self.raw, guidelines="AI slop or fully AI-generated videos are not allowed")
        self.assertEqual(extract.extract_heuristic(raw).ai_policy, "banned")

    def test_ranges_and_audience(self):
        raw = dict(
            self.raw,
            guidelines="12–60 seconds. 40%+ viewers from US, UK. At least 1% engagement.",
        )
        spec = extract.extract_heuristic(raw)
        self.assertEqual((spec.min_len, spec.max_len), (12.0, 60.0))
        self.assertEqual(spec.tier1_percent, 40.0)
        self.assertEqual(spec.engagement_floor, 1.0)

    def test_non_english_and_thin(self):
        raw = dict(self.raw, description="Promovirajte novu pjesmu kroz kreativne videe na TikToku danas svima", guidelines="")
        spec = extract.extract_heuristic(raw)
        self.assertTrue(spec.non_english)
        self.assertTrue(spec.thin_brief)

    def test_llm_fill_only_fills_gaps(self):
        spec = extract.extract_heuristic(self.raw)
        spec.max_len = None

        def client(system, user):
            return '{"min_len": 99, "max_len": 45, "banned_words": ["Apple"]}'

        filled = extract.llm_fill(spec, self.raw, client)
        self.assertEqual(filled.min_len, 15.0)  # kept
        self.assertEqual(filled.max_len, 45)  # filled
        self.assertEqual(filled.banned_words, ["Apple"])

    def test_llm_failure_keeps_spec(self):
        def client(system, user):
            raise LLMError("boom")

        before = self.spec.to_dict()
        self.assertEqual(extract.llm_fill(self.spec, self.raw, client).to_dict(), before)


BEAST_DOC = """STEP 5 / Cut the clip
Vertical 9:16
No AI voiceovers, AI narration, or AI-cloned voices
English content only
Use only footage from the approved folder.
STEP 6 / Write the caption and on-screen text
Every caption must do 3 things.
1. Say what happens in the clip. Example: a close call or a big reaction.
2. Say Beast Games: World Champions is on Prime Video.
3. End with #PrimePartner #BeastGames
STEP 7 / What gets you rejected
❌ Political angles, or jokes about a country or nationality
❌ Reposting another creator's video
❌ Paid promotion or ads of any kind = permanent ban
"""


class RealBriefTests(unittest.TestCase):
    def setUp(self):
        raw = ingest.normalise_campaign(DETAIL)
        raw["docs"] = {"doc": BEAST_DOC}
        self.spec = extract.extract_heuristic(raw)

    def test_caption_phrase_from_say_line(self):
        self.assertIn("Beast Games: World Champions is on Prime Video", self.spec.required_text)
        self.assertNotIn("what happens in the clip", " ".join(self.spec.required_text))

    def test_content_flags(self):
        self.assertTrue(self.spec.no_ai_voice)
        self.assertTrue(self.spec.english_only)
        self.assertTrue(self.spec.official_footage_only)
        self.assertTrue(self.spec.hashtags_last)

    def test_rejection_rules(self):
        # three ❌ lines plus the plain "No AI voiceovers" line
        self.assertEqual(len(self.spec.rejection_rules), 4)
        self.assertTrue(any(r.startswith("Political angles") for r in self.spec.rejection_rules))


class FalsePositiveTests(unittest.TestCase):
    def spec_for(self, guidelines, **extra):
        raw = ingest.normalise_campaign(DETAIL)
        raw["guidelines"] = guidelines
        raw.update(extra)
        return extract.extract_heuristic(raw)

    def test_negated_hashtag_is_banned_not_required(self):
        spec = self.spec_for("No #Ad. Keep the caption short.\nCaption must include #Show")
        self.assertNotIn("#Ad", spec.disclosure)
        self.assertNotIn("#Ad", spec.required_hashtags)
        self.assertIn("#Ad", spec.banned_words)
        self.assertIn("#Show", spec.required_hashtags)

    def test_creator_handles_in_samples_are_not_tags(self):
        text = "Sample: @somecreator (TikTok) 500K views\nTag @brand in every caption\nTag him @friend. Not required."
        spec = self.spec_for(text)
        self.assertEqual(spec.tags, ["brand"])

    def test_structured_mentions_win(self):
        spec = self.spec_for("See @other for samples", mentions=["BRAND"])
        self.assertEqual(spec.tags, ["BRAND"])

    def test_youtube_links_with_different_ids_are_kept(self):
        text = "https://www.youtube.com/watch?v=AAA&t=1s https://www.youtube.com/watch?v=BBB https://www.youtube.com/watch?v=AAA"
        spec = self.spec_for(text)
        self.assertEqual(len([u for u in spec.footage_links if "youtube" in u]), 2)

    def test_rejection_markers_and_plain_no_lines(self):
        spec = self.spec_for("⚠️ NO STORY BOOSTING\n❌ Reposting another creator's video\nNo spamming the same clip across accounts")
        self.assertEqual(len(spec.rejection_rules), 3)
        self.assertTrue(spec.rejection_rules[0].startswith("NO STORY"))


class DisclosureAndHashtagTests(unittest.TestCase):
    def spec_for(self, text, **extra):
        raw = ingest.normalise_campaign(DETAIL)
        raw["description"] = ""  # the shared fixture's description carries its own hashtags
        raw["guidelines"] = text
        raw.update(extra)
        return extract.extract_heuristic(raw)

    def test_optional_hashtags_are_skipped(self):
        spec = self.spec_for(
            "add these three hashtags in this order:\n"
            "POV: making a game #forgepartner #robloxdev #roblox\n"
            "After those three, you can add a few more for reach:\n"
            "#gamedev #ai #coding\n"
        )
        self.assertEqual(spec.disclosure, ["#forgepartner"])
        self.assertEqual(spec.required_hashtags, ["#robloxdev", "#roblox"])

    def test_one_of_disclosure_and_own_line(self):
        spec = self.spec_for(
            "Every post must include one of the following, on its own line:\n"
            "#Ad   #Advertisement   #Sponsored\nMust appear alone on its own separate line\nNo other hashtags allowed"
        )
        self.assertTrue(spec.disclosure_any)
        self.assertTrue(spec.disclosure_own_line)
        self.assertTrue(spec.no_other_hashtags)

    def test_likes_per_thousand_sets_engagement_floor(self):
        self.assertEqual(self.spec_for("You get fewer than 10 likes per 1,000 views.").engagement_floor, 1.0)

    def test_structured_caption_text(self):
        spec = self.spec_for("nothing here", caption_text=["Phrase one", "Phrase two"])
        self.assertEqual(spec.required_text, ["Phrase one", "Phrase two"])

    def test_gated_page_gives_clear_error(self):
        queries = [{"queryKey": ["campaign-disclaimer", CAMPAIGN_ID], "state": {"data": None}}]
        flight = '0:{"state":{"queries":' + json.dumps(queries) + "}}"
        page = "<script>self.__next_f.push([1," + json.dumps(flight) + "])</script>"
        with self.assertRaises(ingest.IngestError) as ctx:
            ingest.find_campaign(page)
        self.assertIn("disclaimer", str(ctx.exception))


class CaptionKeywordTests(unittest.TestCase):
    BOXABL = (
        "A caption that mentions Boxabl. The description/caption must include something "
        "relevant to Boxabl — the Casita, foldable homes, the factory, the product. "
        "Don't post a blank caption."
    )

    def keywords(self, text):
        raw = ingest.normalise_campaign(DETAIL)
        raw["guidelines"] = text
        return extract.extract_heuristic(raw).caption_keywords

    def test_brand_and_product_words(self):
        words = self.keywords(self.BOXABL)
        self.assertEqual(words[0], "Boxabl")
        self.assertIn("Casita", words)
        self.assertIn("foldable homes", words)
        self.assertIn("factory", words)
        self.assertNotIn("product", words)

    def test_tag_only_rule_gives_no_keywords(self):
        self.assertEqual(self.keywords("Caption must mention @BOXABL"), [])


class ParseJsonTests(unittest.TestCase):
    def test_extracts_object_from_prose(self):
        self.assertEqual(parse_json_object('Sure: {"a": {"b": "}"}} done'), {"a": {"b": "}"}})

    def test_rejects_missing(self):
        with self.assertRaises(LLMError):
            parse_json_object("no json")


if __name__ == "__main__":
    unittest.main()
