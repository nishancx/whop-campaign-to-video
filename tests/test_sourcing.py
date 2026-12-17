import contextlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import auto, cli, download, extract, ingest, plan, sourcing  # noqa: E402
from campaign_to_video.llm import LLMError  # noqa: E402
from campaign_to_video.models import CampaignSpec  # noqa: E402
from campaign_to_video.sourcing import Found, SourcingError  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
CID = "11111111-2222-3333-4444-555555555555"

PRINZ = dict(
    name="Prinz 'Do They Let You Hear Me In Heaven' Edits",
    description="Post emotional TV, film, lyric or story edits to Prinz's song. Final goodbyes, losing someone, the moment it hits.",
    categories=["Music"],
    rejection_rules=["No jokes or shock captions about death or grief."],
)


def spec(**kw):
    base = dict(PRINZ)
    base.update(kw)
    return CampaignSpec(**base)


def found(vid="a", title="final goodbye movie scene", duration=90.0, views=1_000_000, channel="Movieclips", query="final goodbye movie scene", **kw):
    return Found("youtube", vid, f"https://www.youtube.com/watch?v={vid}", title, channel, duration, views, query=query, **kw)


class QueryTests(unittest.TestCase):
    def test_theme_queries_for_a_grief_brief(self):
        queries = sourcing.make_queries(spec())
        self.assertEqual(queries[0], "final goodbye movie scene")
        self.assertTrue(all("scene" in q or "cinematic" in q for q in queries))
        self.assertLessEqual(len(queries), 6)

    def test_no_theme_falls_back_to_subject_and_category(self):
        s = CampaignSpec(name="Acme Bikes Clips", description="Show off the bikes.", categories=["Sports"])
        queries = sourcing.make_queries(s)
        self.assertIn("Acme Bikes cinematic footage", queries)
        self.assertIn("Sports cinematic footage", queries)

    def test_film_brief_without_a_theme_adds_a_scene_query(self):
        s = CampaignSpec(name="Acme Show", description="Clip the best movie scenes.", categories=["Entertainment"])
        self.assertTrue(any("movie scene" in q for q in sourcing.make_queries(s)))

    def test_empty_brief_still_gets_a_query(self):
        self.assertEqual(sourcing.make_queries(CampaignSpec()), ["cinematic footage"])

    def test_limit_and_duplicates(self):
        queries = sourcing.make_queries(spec(), limit=3)
        self.assertEqual(len(queries), 3)
        self.assertEqual(len(queries), len({q.lower() for q in queries}))

    def test_parentheses_do_not_leak_into_the_subject(self):
        s = CampaignSpec(name="Acme Rocket (Season Two) Clips", description="x", categories=["Misc"])
        self.assertTrue(any(q.startswith("Acme Rocket cinematic") for q in sourcing.make_queries(s)))
        holiday = CampaignSpec(name="Santa Santana (Leave One Light On) Clips", description="x", categories=["Misc"])
        self.assertTrue(any("christmas" in q for q in sourcing.make_queries(holiday)))  # "Santa" is a holiday theme

    def test_llm_queries_are_used_when_valid(self):
        client = lambda system, user: '{"queries": ["a tearful goodbye at a train station movie scene", " ", "empty chair candle"]}'  # noqa: E731
        self.assertEqual(sourcing.llm_queries(spec(), client), ["a tearful goodbye at a train station movie scene", "empty chair candle"])

    def test_llm_queries_unusable_answers_raise(self):
        for answer in ('{"nothing": 1}', '{"queries": []}', '{"queries": [1, 2]}', "no json"):
            with self.subTest(answer=answer):
                with self.assertRaises(LLMError):
                    sourcing.llm_queries(spec(), lambda s, u, a=answer: a)


class ThemeLineTests(unittest.TestCase):
    def test_grief_brief_has_gentle_lines(self):
        lines = sourcing.theme_lines(spec())
        self.assertGreaterEqual(len(lines), 3)
        banned = ("funny", "lol", "dead", "kill")
        self.assertFalse(any(b in line.lower() for line in lines for b in banned))

    def test_themes_without_lines_give_none(self):
        self.assertEqual(sourcing.theme_lines(CampaignSpec(name="Christmas party", description="x")), [])

    def test_lines_become_the_hook_and_variants(self):
        p = plan.deterministic_plan(spec(sound_required=True), "sound_edit", [], 40.0)
        self.assertEqual(p.hook_text, "I still have your voicemail.")
        self.assertIn("I almost called you today.", p.hook_variants)

    def test_a_sound_edit_ignores_speech_in_the_footage_for_the_hook(self):
        from campaign_to_video.models import Segment

        segs = [Segment(0, 20, "I love you more than anything in the world.")]
        sound = plan.deterministic_plan(spec(), "sound_edit", segs, 40.0)
        clip = plan.deterministic_plan(spec(), "official_clip", segs, 40.0)
        self.assertEqual(sound.hook_text, "I still have your voicemail.")
        self.assertTrue(clip.hook_text.startswith("I love you"))


class ScoringTests(unittest.TestCase):
    def test_too_short_too_long_and_used_are_excluded(self):
        self.assertEqual(sourcing.score(found(duration=5)), -math.inf)
        self.assertEqual(sourcing.score(found(duration=4000)), -math.inf)
        self.assertEqual(sourcing.score(found(vid="x"), used={"x"}), -math.inf)
        self.assertGreater(sourcing.score(found(duration=0)), -math.inf)  # unknown length is allowed

    def test_minimum_length_follows_the_brief(self):
        self.assertEqual(sourcing.score(found(duration=15), min_seconds=30), -math.inf)

    def test_relevance_views_and_channel_help(self):
        base = found(title="unrelated video", views=10, channel="Someone")
        better = found(title="final goodbye movie scene", views=5_000_000, channel="Movieclips")
        self.assertGreater(sourcing.score(better), sourcing.score(base))

    def test_bad_title_words_hurt(self):
        clean = found(title="final goodbye movie scene")
        noisy = found(title="final goodbye movie scene reaction compilation slowed")
        self.assertLess(sourcing.score(noisy), sourcing.score(clean) - 5)

    def test_clip_length_near_ninety_seconds_is_preferred(self):
        self.assertGreater(sourcing.score(found(duration=90)), sourcing.score(found(duration=900)))
        self.assertGreater(sourcing.score(found(duration=90)), sourcing.score(found(duration=12)))

    def test_rank_orders_dedupes_and_drops_excluded(self):
        a = found(vid="a", title="final goodbye movie scene")
        b = found(vid="b", title="something else", views=10, channel="x")
        dup = found(vid="a", title="final goodbye movie scene reaction")  # same video found again, worse title
        short = found(vid="s", duration=3)
        ranked = sourcing.rank([b, dup, a, short])
        self.assertEqual([r.id for r in ranked], ["a", "b"])
        self.assertEqual(ranked[0].title, "final goodbye movie scene")  # the better copy of the repeat won

    def test_rank_is_stable_for_ties(self):
        one, two = found(vid="1", title="b title"), found(vid="2", title="a title")
        one.query = two.query = ""
        self.assertEqual([r.title for r in sourcing.rank([one, two])], ["a title", "b title"])


YT_LINES = "\n".join(
    json.dumps(d)
    for d in (
        {"id": "AAA", "title": "Final goodbye scene", "duration": 120, "view_count": 5000, "channel": "Movieclips"},
        {"id": "LIVE", "title": "stream", "live_status": "is_live"},
        {"id": "BBB", "title": "Another", "duration": None, "uploader": "Someone"},
        {"title": "no id"},
    )
) + "\nnot json at all\n"


class ProviderTests(unittest.TestCase):
    def test_youtube_search_parses_json_lines(self):
        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            results = sourcing.youtube_search("final goodbye", 5, runner=lambda cmd: YT_LINES)
        self.assertEqual([r.id for r in results], ["AAA", "BBB"])
        self.assertEqual(results[0].url, "https://www.youtube.com/watch?v=AAA")
        self.assertEqual((results[0].duration, results[0].views, results[0].channel, results[0].query), (120.0, 5000, "Movieclips", "final goodbye"))
        self.assertEqual(results[1].channel, "Someone")

    def test_youtube_search_command_is_search_only(self):
        seen = []
        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            sourcing.youtube_search("a b", 7, runner=lambda cmd: seen.append(cmd) or "")
        cmd = seen[0]
        self.assertIn("ytsearch7:a b", cmd)
        self.assertIn("--flat-playlist", cmd)
        self.assertNotIn("-o", cmd)  # nothing is downloaded by a search

    def test_youtube_search_without_the_tool(self):
        with mock.patch.object(download, "_ytdlp_command", return_value=None):
            with self.assertRaises(SourcingError):
                sourcing.youtube_search("x")

    def test_a_failing_provider_is_skipped_not_fatal(self):
        calls = []

        def broken(query, per_query):
            calls.append(query)
            raise SourcingError("blocked")

        with mock.patch.dict(sourcing.PROVIDERS, {"youtube": broken, "web": lambda q, n: [found(vid="p")]}), self.assertLogs("campaign_to_video.sourcing", level="WARNING"):
            results = sourcing.search_all(["a", "b", "c"], ["youtube", "web"])
        self.assertEqual(calls, ["a"])  # it stops asking a provider that just failed
        self.assertEqual([r.id for r in results], ["p", "p", "p"])


DDG_PAGE = """
<table>
<tr><td><a rel="nofollow" href="https://www.youtube.com/watch?v=tBQi9La5nxE" class='result-link'>Eddie &amp; Venom's Final Goodbye</a></td></tr>
<tr><td class='result-snippet'>The <b>final</b> goodbye scene from the movie</td></tr>
<tr><td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fvimeo.com%2F57277596&amp;rut=x" class='result-link'>Titanic - the final scene</a></td></tr>
<tr><td class='result-snippet'>Watch on Vimeo</td></tr>
<tr><td><a rel="nofollow" href="https://www.instagram.com/popular/goodbye/" class='result-link'>Instagram goodbye scenes</a></td></tr>
<tr><td><a rel="nofollow" href="https://blog.example.com/best-goodbye-scenes" class='result-link'>Best goodbye scenes list</a></td></tr>
<tr><td class='result-snippet'>Our ten favourite goodbye scenes</td></tr>
<tr><td><a rel="nofollow" href="javascript:void(0)" class='result-link'>Not a link</a></td></tr>
</table>
"""

BLOG = """
<html><head><title>Best goodbye scenes &amp; why they work</title></head><body>
<iframe src="https://www.youtube.com/embed/AAAAAAAAAAA?rel=0"></iframe>
<a href="https://www.youtube.com/watch?v=BBBBBBBBBBB&t=30s">scene two</a>
<video><source src="/media/clip.mp4?x=1" type="video/mp4"></video>
<a href="https://www.youtube.com/embed/AAAAAAAAAAA">again</a>
<a href="https://example.com/about">about</a>
</body></html>
"""


class WebSearchTests(unittest.TestCase):
    def test_result_page_is_parsed_with_snippets_and_wrapped_links(self):
        results = sourcing.parse_ddg_lite(DDG_PAGE)
        self.assertEqual([r[1] for r in results], [
            "https://www.youtube.com/watch?v=tBQi9La5nxE", "https://vimeo.com/57277596",
            "https://www.instagram.com/popular/goodbye/", "https://blog.example.com/best-goodbye-scenes",
        ])
        self.assertEqual(results[0][0], "Eddie & Venom's Final Goodbye")
        self.assertEqual(results[0][2], "The final goodbye scene from the movie")

    def test_video_links_inside_a_page(self):
        links = sourcing.video_links(BLOG, "https://blog.example.com/best")
        self.assertEqual(links, [
            "https://www.youtube.com/watch?v=AAAAAAAAAAA", "https://www.youtube.com/watch?v=BBBBBBBBBBB",
            "https://blog.example.com/media/clip.mp4?x=1",
        ])  # embed and watch forms become one canonical link; duplicates and plain links are dropped

    def test_other_video_sites_and_short_links(self):
        page = '<a href="https://vimeo.com/123456789">v</a> <a href="https://www.dailymotion.com/video/x8abc12">d</a> <a href="https://youtu.be/CCCCCCCCCCC">y</a> <a href="https://youtube.com/shorts/DDDDDDDDDDD">s</a>'
        links = sourcing.video_links(page, "https://x.test/")
        self.assertIn("https://vimeo.com/123456789", links)
        self.assertIn("https://www.dailymotion.com/video/x8abc12", links)
        self.assertIn("https://www.youtube.com/watch?v=CCCCCCCCCCC", links)
        self.assertIn("https://www.youtube.com/watch?v=DDDDDDDDDDD", links)

    def search(self, **kw):
        seen = {}

        def search_page(query):
            seen["query"] = query
            return DDG_PAGE

        opened = []

        def fetcher(url):
            opened.append(url)
            return BLOG

        results = sourcing.web_search("final goodbye movie scene", 8, search_page=search_page, page_fetcher=fetcher, pause=0, **kw)
        return results, seen, opened

    def test_results_become_candidates_and_pages_are_opened(self):
        results, seen, opened = self.search()
        self.assertEqual(seen["query"], "final goodbye movie scene video")
        self.assertEqual(opened, ["https://blog.example.com/best-goodbye-scenes"])  # the video links were used as they are
        by_url = {r.url: r for r in results}
        self.assertEqual(by_url["https://www.youtube.com/watch?v=tBQi9La5nxE"].provider, "youtube")  # dedupes with the YouTube search
        self.assertEqual(by_url["https://vimeo.com/57277596"].provider, "web")
        self.assertIn("https://blog.example.com/media/clip.mp4?x=1", by_url)
        self.assertEqual(by_url["https://www.youtube.com/watch?v=AAAAAAAAAAA"].title, "Best goodbye scenes list")
        self.assertNotIn("instagram", " ".join(by_url))  # login-walled sites are skipped
        self.assertEqual(by_url["https://www.youtube.com/watch?v=tBQi9La5nxE"].snippet, "The final goodbye scene from the movie")

    def test_position_follows_the_search_order(self):
        results, _, _ = self.search()
        positions = {r.url: r.position for r in results}
        self.assertEqual(positions["https://www.youtube.com/watch?v=tBQi9La5nxE"], 0)
        self.assertEqual(positions["https://vimeo.com/57277596"], 1)

    def test_page_opening_is_limited(self):
        page = "".join(f"<tr><td><a href=\"https://site{i}.example.com/p\" class='result-link'>Page {i}</a></td></tr>" for i in range(10))
        opened = []
        sourcing.web_search("q video", 10, search_page=lambda q: page, page_fetcher=lambda u: opened.append(u) or "", max_pages=3, pause=0)
        self.assertEqual(len(opened), 3)

    def test_query_already_mentioning_video_is_not_changed(self):
        seen = {}
        sourcing.web_search("goodbye video clips", 3, search_page=lambda q: seen.setdefault("q", q) and "", pause=0)
        self.assertEqual(seen["q"], "goodbye video clips")

    def test_empty_results_and_unreadable_pages(self):
        self.assertEqual(sourcing.web_search("x", 3, search_page=lambda q: "<html></html>", pause=0), [])
        page = "<tr><td><a href=\"https://blog.example.com/a\" class='result-link'>A</a></td></tr>"
        self.assertEqual(sourcing.web_search("x", 3, search_page=lambda q: page, page_fetcher=lambda u: "", pause=0), [])

    def test_a_blocked_search_page_is_an_error(self):
        class Resp:
            status = 202
            headers = {}

            def read(self):
                return b""

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        with mock.patch.object(sourcing.urllib.request, "urlopen", return_value=Resp()):
            with self.assertRaises(SourcingError) as ctx:
                sourcing._ddg_lite("anything")
        self.assertIn("202", str(ctx.exception))

    def test_available_providers(self):
        with mock.patch.object(download, "_ytdlp_command", return_value=["y"]), mock.patch("campaign_to_video.capture.find_chrome", return_value=None):
            self.assertEqual(sourcing.available_providers(), ["youtube", "studios", "web"])
        with mock.patch.object(download, "_ytdlp_command", return_value=None), mock.patch("campaign_to_video.capture.find_chrome", return_value=None):
            self.assertEqual(sourcing.available_providers(), ["web"])  # web search needs no tool

    def test_search_position_gives_a_small_bonus(self):
        first, last = found(vid="1"), found(vid="2")
        first.position, last.position = 0, 9
        self.assertGreater(sourcing.score(first), sourcing.score(last))

    def test_snippet_words_count_for_relevance(self):
        plain = found(title="clip", query="final goodbye movie scene")
        described = found(title="clip", query="final goodbye movie scene", snippet="the final goodbye scene in the movie")
        self.assertGreater(sourcing.score(described), sourcing.score(plain))


class WebDownloadTests(unittest.TestCase):
    def test_vimeo_and_dailymotion_go_through_yt_dlp(self):
        with mock.patch.object(download, "_ytdlp_command", return_value=["y"]):
            for url in ("https://vimeo.com/57277596", "https://player.vimeo.com/video/57277596", "https://www.dailymotion.com/video/xa5p5x8", "https://dai.ly/x8abc12"):
                c = download.classify(url)
                self.assertEqual((c.kind, c.supported), ("ytdlp", True), url)
            for url in ("https://vimeo.com/channels/staffpicks", "https://www.dailymotion.com/playlist/x6hvh6", "https://vimeo.com/"):
                self.assertFalse(download.classify(url).supported, url)
        with mock.patch.object(download, "_ytdlp_command", return_value=None):
            c = download.classify("https://vimeo.com/57277596")
        self.assertEqual((c.kind, c.supported), ("ytdlp", False))
        self.assertIn("yt-dlp", c.note)

    def test_ytdlp_kind_is_downloaded_by_yt_dlp(self):
        cand = download.Candidate("https://vimeo.com/57277596", "ytdlp", True)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(download, "_youtube", return_value=Path(tmp) / "a.mp4") as yt, mock.patch.object(download, "_validated", return_value=([Path(tmp) / "a.mp4"], [])):
            download.download(cand, Path(tmp))
        self.assertEqual(yt.call_count, 1)

    def test_direct_files_on_any_public_host_only_when_allowed(self):
        with mock.patch.object(download.socket, "getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
            self.assertEqual(download.classify("https://cdn.example.org/v/clip.mp4", allow_any_host=True).kind, "direct")
            self.assertFalse(download.classify("https://cdn.example.org/v/clip.mp4").supported)  # not allowed by default

    def test_private_and_unresolvable_hosts_are_refused(self):
        for host in ("localhost", "127.0.0.1", "10.0.0.5", "192.168.1.9", "169.254.169.254", "[::1]", "printer.local", "db.internal", ""):
            self.assertFalse(download.is_public_host(host), host)
        with mock.patch.object(download.socket, "getaddrinfo", return_value=[(2, 1, 6, "", ("10.1.2.3", 443))]):
            self.assertFalse(download.is_public_host("sneaky.example.com"))  # a public name that points inside
        with mock.patch.object(download.socket, "getaddrinfo", side_effect=OSError("no such host")):
            self.assertFalse(download.is_public_host("nope.example.com"))
        with mock.patch.object(download.socket, "getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
            self.assertTrue(download.is_public_host("example.com"))

    def test_search_downloads_allow_any_host_only_for_web_results(self):
        seen = []
        real = download.classify

        def spy(url, allow_any_host=False):
            seen.append(allow_any_host)
            return real(url, allow_any_host)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(download, "classify", spy), mock.patch.object(download, "download", return_value=[]):
            sourcing._download(Found("web", "1", "https://vimeo.com/57277596"), Path(tmp), 1)
            sourcing._download(Found("youtube", "2", "https://www.youtube.com/watch?v=AAAAAAAAAAA"), Path(tmp), 1)
        self.assertEqual(seen, [True, False])


class RealFootageTests(unittest.TestCase):
    def brief(self, text):
        return extract.extract_heuristic({"id": "c", "name": "n", "description": "x" * 160, "guidelines": text, "docs": {}, "payout": {}})

    def test_briefs_that_ask_for_real_footage(self):
        for text in ("Use real footage only.", "AI slop or fully AI-generated videos are not allowed", "No AI-generated footage", "no AI video please"):
            with self.subTest(text=text):
                self.assertTrue(self.brief(text).real_footage_required)
        for text in ("Create original edits with the supplied material.", "Lead with emotional TV and film edits."):
            self.assertFalse(self.brief(text).real_footage_required, text)

    def test_checklist_asks_for_a_human_check(self):
        items = qa_manual(spec(real_footage_required=True))
        self.assertTrue(any("not AI-generated" in i for i in items))
        self.assertFalse(any("AI-generated" in i for i in qa_manual(spec())))

    def test_markers_found_in_titles_descriptions_and_tags(self):
        self.assertEqual(sourcing.ai_markers("Made with Sora | AI generated short film #aivideo"), ["#aivideo", "ai generated", "sora"])
        self.assertEqual(sourcing.ai_markers("Official Music Video"), [])
        self.assertEqual(sourcing.ai_markers("Kling and Runway test reel"), ["kling", "runway"])
        self.assertEqual(sourcing.ai_markers("Sora is a name"), ["sora"])

    def test_a_result_that_says_it_is_ai_made_is_never_ranked(self):
        self.assertEqual(sourcing.score(found(title="Final goodbye scene (AI generated)")), -math.inf)
        self.assertEqual(sourcing.score(found(tags=["veo", "sad"])), -math.inf)
        marked = found(); marked.ai_markers = ["sora"]
        self.assertEqual(sourcing.score(marked), -math.inf)
        self.assertGreater(sourcing.score(found()), -math.inf)

    def test_trailers_rank_below_scenes_unless_asked_for(self):
        scene = found(vid="s", title="Final Goodbye Scene (8/8) | Movieclips")
        trailer = found(vid="t", title="Final Goodbye | Official Trailer", views=50_000_000)
        self.assertGreater(sourcing.score(scene), sourcing.score(trailer) + 3)
        asked = found(vid="t2", title="Final Goodbye | Official Trailer", query="final goodbye trailer")
        self.assertGreater(sourcing.score(asked), sourcing.score(trailer))

    def test_a_result_sharing_no_words_with_the_search_is_marked_down(self):
        off = found(vid="o", title="Mission Impossible Reckoning", query="sad crying cinema")
        on = found(vid="n", title="Sad crying cinema moment", query="sad crying cinema")
        self.assertGreater(sourcing.score(on), sourcing.score(off) + 3)

    def test_channels_that_burn_in_a_logo_rank_below_clean_ones(self):
        clean = found(vid="c", channel="Some Film Fan")
        for channel in ("Movieclips", "FilmSelect Trailer", "Fandango Movieclips"):
            self.assertGreater(sourcing.score(clean), sourcing.score(found(vid="m", channel=channel)) + 3, channel)
        self.assertGreater(sourcing.score(clean), sourcing.score(found(vid="t", channel="Someone", title="Final goodbye scene | Movieclips")) + 3)

    def test_movieclips_is_not_searched_as_a_studio(self):
        self.assertNotIn("Movieclips", sourcing.STUDIO_CHANNELS)

    def test_official_channels_rank_higher(self):
        plain, official = found(vid="1", channel="Someone"), found(vid="2", channel="Someone")
        official.official = True
        self.assertGreater(sourcing.score(official), sourcing.score(plain) + 1.5)

    def test_inspection_reads_details_and_flags_ai(self):
        info = json.dumps({"description": "Made with Veo 3. Sad scene.", "tags": ["sad", "film"], "formats": [{"height": 360}, {"height": 1080, "width": 1920}], "duration": 95, "view_count": 777, "channel": "Some Channel"})
        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            item = sourcing.inspect(found(vid="a", duration=0, views=0), runner=lambda cmd: info)
        self.assertEqual((item.height, item.width, item.duration, item.views, item.channel), (1080, 1920, 95.0, 777, "Some Channel"))
        self.assertEqual(item.ai_markers, ["veo 3"])
        self.assertIn("film", item.tags)

    def test_inspection_failure_leaves_the_result_alone(self):
        def broken(cmd):
            raise SourcingError("blocked")

        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            item = sourcing.inspect(found(vid="a"), runner=broken)
        self.assertEqual((item.height, item.ai_markers), (0, []))

    def test_inspection_skips_hosts_yt_dlp_does_not_handle(self):
        called = []
        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            sourcing.inspect(Found("web", "1", "https://example.com/clip.mp4"), runner=lambda cmd: called.append(cmd) or "{}")
        self.assertEqual(called, [])


def qa_manual(s):
    from campaign_to_video import qa

    return qa.manual_review(s)


class StudioSearchTests(unittest.TestCase):
    ROW = json.dumps({"id": "AAAAAAAAAAA", "title": "Goodbye | Squid Game", "duration": 120, "view_count": 9000, "channel": "Netflix"})

    def test_each_channel_is_searched_and_results_are_official(self):
        seen = []

        def runner(cmd):
            seen.append(cmd)
            return self.ROW

        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            results = sourcing.studios_search("goodbye scene", 5, runner=runner, channels=["Movieclips", "netflix"])
        self.assertEqual(len(seen), 2)
        self.assertTrue(any("@Movieclips/search?query=goodbye+scene" in " ".join(c) for c in seen))
        self.assertTrue(all("--flat-playlist" in c for c in seen))
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r.official and r.url == "https://www.youtube.com/watch?v=AAAAAAAAAAA" for r in results))
        self.assertEqual(results[0].tags, ["@Movieclips"])

    def test_a_failing_channel_is_skipped(self):
        def runner(cmd):
            if "@bad/" in " ".join(cmd):
                raise SourcingError("no such channel")
            return self.ROW

        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            results = sourcing.studios_search("x", 5, runner=runner, channels=["bad", "good"])
        self.assertEqual(len(results), 1)

    def test_default_uses_the_first_few_channels_only(self):
        seen = []
        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            sourcing.studios_search("x", 5, runner=lambda cmd: seen.append(cmd) or "")
        self.assertEqual(len(seen), sourcing.DEFAULT_STUDIOS)

    def test_without_yt_dlp(self):
        with mock.patch.object(download, "_ytdlp_command", return_value=None):
            with self.assertRaises(SourcingError):
                sourcing.studios_search("x")

    def test_studio_search_uses_only_the_first_phrases(self):
        calls = []
        with mock.patch.dict(sourcing.PROVIDERS, {"studios": lambda q, n: calls.append(q) or []}):
            sourcing.search_all(["a", "b", "c", "d"], ["studios"])
        self.assertEqual(calls, ["a", "b"])

    def test_available_providers_include_studios_with_yt_dlp(self):
        with mock.patch.object(download, "_ytdlp_command", return_value=["y"]), mock.patch("campaign_to_video.capture.find_chrome", return_value=None):
            self.assertEqual(sourcing.available_providers(), ["youtube", "studios", "web"])


class FindFootageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name) / "footage"

    def tearDown(self):
        self.tmp.cleanup()

    def run_find(self, results, count=2, fail_ids=(), **kw):
        downloaded = []

        def searcher(queries, providers, per_query):
            return results

        def downloader(item, folder, max_bytes):
            downloaded.append(item.id)
            if item.id in fail_ids:
                raise download.DownloadError("blocked")
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{item.id}.mp4"
            path.write_bytes(b"x")
            return [path]

        records = sourcing.find_footage(spec(), self.folder, count, searcher=searcher, downloader=downloader, **kw)
        return records, downloaded

    def test_downloads_the_best_ranked_first(self):
        results = [found(vid="low", title="meh", views=5, channel="x"), found(vid="top"), found(vid="mid", title="final goodbye clip", views=5000)]
        records, downloaded = self.run_find(results, count=2)
        self.assertEqual(downloaded[0], "top")
        self.assertEqual(len(records), 2)

    def test_records_say_where_each_file_came_from_and_that_licences_are_unchecked(self):
        records, _ = self.run_find([found(vid="top", title="The Scene")], count=1)
        record = records[0]
        self.assertEqual((record["file"], record["provider"], record["url"], record["licence"]), ("top.mp4", "youtube", "https://www.youtube.com/watch?v=top", "not checked"))
        saved = json.loads((self.folder / "sources.json").read_text())
        self.assertEqual(saved[0]["title"], "The Scene")
        self.assertEqual(sourcing.source_for(self.folder, "top.mp4")["channel"], "Movieclips")
        self.assertIsNone(sourcing.source_for(self.folder, "missing.mp4"))

    def test_sources_accumulate_across_runs(self):
        self.run_find([found(vid="one")], count=1)
        self.run_find([found(vid="two")], count=1)
        self.assertEqual([r["file"] for r in json.loads((self.folder / "sources.json").read_text())], ["one.mp4", "two.mp4"])

    def test_failed_downloads_are_skipped(self):
        results = [found(vid="bad"), found(vid="ok", title="final goodbye clip")]
        with self.assertLogs("campaign_to_video.sourcing", level="WARNING"):
            records, downloaded = self.run_find(results, count=1, fail_ids={"bad"})
        self.assertEqual([r["id"] for r in records], ["ok"])
        self.assertEqual(sorted(downloaded), ["bad", "ok"])

    def test_gives_up_after_three_times_the_wanted_count(self):
        results = [found(vid=f"v{i}", title=f"final goodbye {i}") for i in range(20)]
        with self.assertLogs("campaign_to_video.sourcing", level="WARNING"), self.assertRaises(SourcingError):
            self.run_find(results, count=2, fail_ids={f"v{i}" for i in range(20)})

    def test_nothing_usable_is_an_error_with_advice(self):
        with self.assertRaises(SourcingError) as ctx:
            self.run_find([found(duration=3)], count=1)
        self.assertIn("--queries", str(ctx.exception))

    def test_inspection_skips_ai_marked_and_low_resolution_videos(self):
        def inspector(item):
            if item.id == "ai":
                item.ai_markers = ["sora"]
            if item.id == "blurry":
                item.height = 360
            if item.id == "fine":
                item.height = 1080
            return item

        results = [found(vid="ai", views=3_000_000), found(vid="blurry", views=2_000_000), found(vid="fine", views=1_000_000)]  # ranked in this order
        downloaded = []

        def downloader(item, folder, max_bytes):
            downloaded.append(item.id)
            return [self.touch(folder / f"{item.id}.mp4")]

        with self.assertLogs("campaign_to_video.sourcing", level="WARNING") as logs:
            records = sourcing.find_footage(spec(), self.folder, 1, searcher=lambda q, p, n: results, downloader=downloader, inspector=inspector)
        self.assertEqual(downloaded, ["fine"])
        self.assertEqual([r["id"] for r in records], ["fine"])
        self.assertTrue(any("AI-generated" in line for line in logs.output))
        self.assertTrue(any("360p" in line for line in logs.output))
        self.assertIn("not verified", records[0]["real_footage"])

    def test_a_temporary_youtube_block_is_waited_out_once(self):
        calls = []

        def downloader(item, folder, max_bytes):
            calls.append(item.id)
            if len(calls) == 1:
                raise download.DownloadError("yt-dlp failed: Sign in to confirm you're not a bot")
            return [self.touch(folder / "a.mp4")]

        with mock.patch.object(sourcing.time, "sleep") as sleep, self.assertLogs("campaign_to_video.sourcing", level="WARNING"):
            records = sourcing.find_footage(spec(), self.folder, 1, searcher=lambda q, p, n: [found(vid="a")], downloader=downloader, blocked_wait=7)
        self.assertEqual((calls, len(records)), (["a", "a"], 1))
        sleep.assert_called_once_with(7)

    def touch(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return path

    def test_already_used_videos_are_not_found_again(self):
        records, downloaded = self.run_find([found(vid="used"), found(vid="fresh", title="final goodbye clip")], count=1, used={"used"})
        self.assertEqual(downloaded, ["fresh"])

    def test_given_queries_beat_generated_ones(self):
        seen = {}

        def searcher(queries, providers, per_query):
            seen["queries"], seen["per_query"] = queries, per_query
            return [found()]

        sourcing.find_footage(spec(), self.folder, 1, queries=["my own phrase"], per_query=3, searcher=searcher,
                              downloader=lambda i, f, m: [self.touch(f / "a.mp4")])
        self.assertEqual((seen["queries"], seen["per_query"]), (["my own phrase"], 3))

    def test_llm_phrases_are_used_and_a_bad_llm_falls_back_to_rules(self):
        seen = []

        def searcher(queries, providers, per_query):
            seen.append(queries)
            return [found()]

        dl = lambda i, f, m: [self.touch(f / "a.mp4")]  # noqa: E731
        good = lambda s, u: '{"queries": ["llm phrase one"]}'  # noqa: E731
        sourcing.find_footage(spec(), self.folder, 1, llm=good, searcher=searcher, downloader=dl)
        self.assertEqual(seen[-1], ["llm phrase one"])
        bad = lambda s, u: "I cannot help"  # noqa: E731
        with self.assertLogs("campaign_to_video.sourcing", level="WARNING"):
            sourcing.find_footage(spec(), self.folder, 1, llm=bad, searcher=searcher, downloader=dl)
        self.assertEqual(seen[-1][0], "final goodbye movie scene")


class BriefRuleTests(unittest.TestCase):
    def test_provided_only_flag_reaches_the_spec(self):
        detail = {"id": CID, "name": "n", "configuration": {"rules": {"source": {"mustUseProvided": True}}}}
        raw = ingest.normalise_campaign(detail)
        self.assertTrue(raw["provided_only"])
        s = extract.extract_heuristic({**raw, "description": "x" * 200, "guidelines": "", "docs": {}})
        self.assertTrue(s.provided_footage_only)
        self.assertFalse(extract.extract_heuristic({"id": "c", "name": "n", "description": "x" * 200, "guidelines": "", "docs": {}, "payout": {}}).provided_footage_only)


class FakeArgs:
    def __init__(self, **kw):
        self.count, self.queries, self.max_mb, self.find_per_query = 1, None, 1024, 8
        self.find = self.no_find = self.no_download = False
        self.footage_dir = None
        self.link_limit, self.files_per_folder = 3, 6
        self.__dict__.update(kw)


class AutoSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name) / "footage"

    def tearDown(self):
        self.tmp.cleanup()

    def test_provided_only_briefs_are_never_searched(self):
        with mock.patch.object(sourcing, "find_footage", side_effect=AssertionError("must not search")), self.assertLogs("campaign_to_video", level="WARNING") as logs:
            auto._search_footage(FakeArgs(), spec(provided_footage_only=True), self.folder, None)
        self.assertTrue(any("only the footage it provides" in line for line in logs.output))
        with mock.patch.object(sourcing, "find_footage", side_effect=AssertionError("must not search")), self.assertLogs("campaign_to_video", level="WARNING"):
            auto._search_footage(FakeArgs(), spec(official_footage_only=True), self.folder, None)

    def test_queries_option_and_known_sources_are_passed_on(self):
        self.folder.mkdir()
        (self.folder / "sources.json").write_text(json.dumps([{"id": "seen1", "file": "x.mp4"}]))
        with mock.patch.object(sourcing, "find_footage") as finder:
            auto._search_footage(FakeArgs(queries=" a b ; c ;; ", count=3), spec(), self.folder, "LLM")
        kwargs = finder.call_args.kwargs
        self.assertEqual(kwargs["queries"], ["a b", "c"])
        self.assertEqual(kwargs["used"], {"seen1"})
        self.assertEqual(finder.call_args.args[2], 4)  # asks for one more than needed, for rotation
        self.assertEqual(kwargs["llm"], "LLM")

    def test_a_failed_search_is_a_warning_not_a_crash(self):
        with mock.patch.object(sourcing, "find_footage", side_effect=SourcingError("nothing")), self.assertLogs("campaign_to_video", level="WARNING") as logs:
            auto._search_footage(FakeArgs(), spec(), self.folder, None)
        self.assertTrue(any("nothing" in line for line in logs.output))

    def test_search_cap_never_exceeds_the_download_cap(self):
        with mock.patch.object(sourcing, "find_footage") as finder:
            auto._search_footage(FakeArgs(max_mb=100), spec(), self.folder, None)
            auto._search_footage(FakeArgs(max_mb=5000), spec(), self.folder, None)
        caps = [c.kwargs["max_bytes"] for c in finder.call_args_list]
        self.assertEqual(caps, [100 * 1024 * 1024, sourcing.DEFAULT_MAX_BYTES])

    def test_get_footage_searches_only_when_needed(self):
        with mock.patch.object(auto.pick, "scan_clips", return_value=[]), mock.patch.object(auto, "_search_footage") as search:
            auto._get_footage(FakeArgs(), spec(), self.folder)
            self.assertEqual(search.call_count, 1)
            auto._get_footage(FakeArgs(no_find=True), spec(), self.folder)
            auto._get_footage(FakeArgs(footage_dir=self.folder), spec(), self.folder)
            self.assertEqual(search.call_count, 1)  # --no-find and --footage-dir both skip the search
        with mock.patch.object(auto.pick, "scan_clips", return_value=["clip"]), mock.patch.object(auto, "_search_footage") as search:
            auto._get_footage(FakeArgs(), spec(), self.folder)
            self.assertEqual(search.call_count, 0)  # clips exist: no search
            auto._get_footage(FakeArgs(find=True), spec(), self.folder)
            self.assertEqual(search.call_count, 1)  # --find asks for more

    def test_checklist_names_where_search_footage_came_from(self):
        path = Path(self.tmp.name) / "list.txt"
        report = {"checks": [], "manual_review": []}
        source = {"title": "The Scene", "channel": "Movieclips", "provider": "youtube", "url": "https://www.youtube.com/watch?v=a"}
        auto._write_checklist(path, spec(), report, "", source)
        text = path.read_text()
        self.assertIn("FOOTAGE WAS FOUND BY SEARCH (licence not checked", text)
        self.assertIn("cannot see AI footage that does not say so", text)
        self.assertIn("https://www.youtube.com/watch?v=a", text)
        auto._write_checklist(path, spec(), report, "", None)
        self.assertNotIn("FOUND BY SEARCH", path.read_text())


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are required")
class EndToEndTests(unittest.TestCase):
    def test_a_brief_without_footage_gets_searched_footage_and_a_video(self):
        detail = {
            "id": CID, "name": "Prinz Test Edits",
            "description": "Post emotional TV and film edits with goodbye scenes. Final goodbyes, losing someone, the moment it hits. Official sound only.",
            "configuration": {
                "content": {"contentTypes": [{"name": "UGC (Faceless)"}, {"name": "Sound"}], "guidelines": "Use the sound we provide\nClips must be at least 6 seconds long.\nNo explicit content"},
                "payoutModel": [{"platform": "tiktok", "rate": 150, "minPayout": 100, "maxPayout": 1000}],
            },
        }
        queries = [{"queryKey": ["campaigns", "detail", CID], "state": {"data": detail}}]
        flight = '0:{"state":{"queries":' + json.dumps(queries) + "}}"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            page = root / "page.html"
            page.write_text("<script>self.__next_f.push([1," + json.dumps(flight) + "])</script>", encoding="utf-8")

            def fake_find(s, folder, count, **kwargs):
                folder.mkdir(parents=True, exist_ok=True)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=480x270:rate=15:duration=14",
                                "-f", "lavfi", "-i", "sine=frequency=300:duration=14", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(folder / "scene.mp4")], check=True)
                record = {"id": "vid1", "file": "scene.mp4", "provider": "youtube", "url": "https://www.youtube.com/watch?v=vid1", "title": "Final goodbye scene", "channel": "Movieclips", "licence": "not checked"}
                (folder / "sources.json").write_text(json.dumps([record]))
                return [record]

            out = io.StringIO()
            from campaign_to_video import build as build_module

            real_build, subtitles_given = build_module.build_video, []

            def spy(src, dest, start, end, hook, segments, *rest, **kw):
                subtitles_given.append(list(segments))
                return real_build(src, dest, start, end, hook, segments, *rest, **kw)

            with mock.patch.object(sourcing, "find_footage", fake_find), mock.patch.object(auto.transcribe, "model_cached", return_value=False), \
                    mock.patch.object(cli, "build_video", spy), contextlib.redirect_stdout(out):
                code = cli.main([str(page), "--cache", str(root / "cache"), "--out", str(root / "out"), "--no-llm", "--layout", "crop", "--retention", "off", "--montage", "off"])
            self.assertEqual(code, auto.EXIT_OK, out.getvalue())
            self.assertEqual(subtitles_given, [[]])  # a sound edit gets new audio, so no speech subtitles
            ready = root / "out" / "ready"
            self.assertEqual(len(list(ready.glob("*.mp4"))), 1)
            checklist = next(ready.glob("*.checklist.txt")).read_text()
            self.assertIn("FOOTAGE WAS FOUND BY SEARCH", checklist)
            self.assertIn("Movieclips", checklist)
            caption = next(p for p in ready.glob("*.txt") if not p.name.endswith("checklist.txt")).read_text()
            self.assertTrue(caption.splitlines()[0].startswith("I still have your voicemail"))  # themed line, not a generic label


if __name__ == "__main__":
    unittest.main()
