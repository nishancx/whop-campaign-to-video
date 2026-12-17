import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import auto, cli, download, lyrics, montage, sourcing  # noqa: E402
from campaign_to_video.models import CampaignSpec, Segment  # noqa: E402
from campaign_to_video.sourcing import Found  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
CID = "11111111-2222-3333-4444-555555555555"
TITLE = "Do They Let You Hear Me In Heaven"


def spec(**kw):
    base = dict(name=f"Prinz '{TITLE}' Edits", description="Post emotional TV and film edits. Final goodbyes, losing someone.", min_len=6.0)
    base.update(kw)
    return CampaignSpec(**base)


def seg(start, end, text, words=None):
    return Segment(start, end, text, words or [])


class SongFromBriefTests(unittest.TestCase):
    def test_title_and_artist_from_the_campaign_name(self):
        self.assertEqual(lyrics.song_from_spec(spec()), (TITLE, "Prinz"))
        self.assertEqual(lyrics.song_from_spec(spec(name="Jane Doe “Don't Look Back” Sound Campaign")), ("Don't Look Back", "Jane Doe"))
        self.assertEqual(lyrics.song_from_spec(spec(name="Santa Santana 'Leave' Clipping")), ("Leave", "Santa Santana"))

    def test_no_song_when_the_name_has_no_quotes(self):
        self.assertEqual(lyrics.song_from_spec(spec(name="Sophia Galate Clipping")), ("", ""))


class SongSearchTests(unittest.TestCase):
    def item(self, vid, title, duration=200, views=1_000_000, channel="Prinz"):
        return {"id": vid, "title": title, "duration": duration, "view_count": views, "channel": channel}

    def test_ranking_drops_slowed_remixed_and_wrong_length_versions(self):
        items = [
            self.item("a", f"Prinz - {TITLE} (slowed + reverb)"),
            self.item("b", f"Prinz - {TITLE} (Official Audio)"),
            self.item("c", f"{TITLE} (remix)"),
            self.item("d", f"Prinz - {TITLE} (live)"),
            self.item("e", f"Prinz - {TITLE}", duration=1800),
            self.item("f", "Something else entirely"),
        ]
        self.assertEqual([i["id"] for i in lyrics.rank_song_results(items, TITLE, "Prinz")], ["b"])

    def test_the_official_audio_beats_a_plain_upload(self):
        items = [self.item("plain", f"{TITLE} Prinz", channel="Fan"), self.item("official", f"Prinz - {TITLE} (Official Audio)")]
        self.assertEqual(lyrics.rank_song_results(items, TITLE, "Prinz")[0]["id"], "official")

    def test_find_song_downloads_the_best_match_once(self):
        calls = []

        def runner(cmd):
            calls.append(cmd)
            if any(str(c).startswith("ytsearch") for c in cmd):
                return json.dumps(self.item("abc123", f"Prinz - {TITLE} (Official Audio)")) + "\n"
            path = Path(cmd[cmd.index("-o") + 1].replace("%(id)s", "abc123").replace("%(ext)s", "m4a"))
            path.write_bytes(b"audio")
            return str(path) + "\n"

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            first = lyrics.find_song(TITLE, "Prinz", Path(tmp), runner=runner)
            again = lyrics.find_song(TITLE, "Prinz", Path(tmp), runner=runner)
        self.assertEqual((first.name, again), ("abc123.m4a", first))
        self.assertEqual(len(calls), 3)  # search, download, then a second search that finds the saved file
        self.assertIn("--geo-bypass-country", calls[0])

    def test_nothing_found_or_no_yt_dlp_gives_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
                self.assertIsNone(lyrics.find_song(TITLE, "Prinz", Path(tmp), runner=lambda cmd: ""))
            with mock.patch.object(download, "_ytdlp_command", return_value=None):
                self.assertIsNone(lyrics.find_song(TITLE, "Prinz", Path(tmp)))


class WindowTests(unittest.TestCase):
    SONG = [
        seg(0.0, 6.0, "soft intro words here"),
        seg(10.0, 14.0, "do they let you hear me in heaven"),
        seg(14.0, 18.0, "i hope you know"),
        seg(18.0, 22.0, "i'd give anything"),
        seg(40.0, 44.0, "do they let you hear me in heaven"),
        seg(44.0, 50.0, "last line of the song"),
    ]

    def test_starts_just_before_the_first_title_line(self):
        start, length, heard = lyrics.choose_window(self.SONG, TITLE, 27.0, song_end=60.0)
        self.assertEqual((start, length, heard), (9.0, 27.0, True))

    def test_window_does_not_run_past_the_end_of_the_song(self):
        start, length, heard = lyrics.choose_window(self.SONG[4:], TITLE, 27.0, song_end=50.0)
        self.assertEqual((start, length), (23.0, 27.0))
        start, length, _ = lyrics.choose_window(self.SONG[4:], TITLE, 27.0, song_end=30.0)
        self.assertEqual(start, 3.0)

    def test_no_title_line_falls_back_to_the_first_words(self):
        start, _, heard = lyrics.choose_window([seg(5.0, 9.0, "other words"), seg(9.0, 12.0, "more")], TITLE, 20.0, song_end=60.0)
        self.assertEqual((start, heard), (4.0, False))

    def test_no_lines_at_all(self):
        self.assertEqual(lyrics.choose_window([], TITLE, 20.0), (0.0, 20.0, False))

    def test_stretch_times_start_at_zero_and_words_move_with_them(self):
        words = [{"start": 10.2, "end": 10.6, "word": "do"}, {"start": 10.6, "end": 11.0, "word": "they"}]
        stretch = lyrics.cut_stretch([seg(10.0, 14.0, "do they", words), seg(2.0, 5.0, "early")], 9.0, 27.0)
        self.assertEqual(len(stretch), 1)
        self.assertEqual((stretch[0].start, stretch[0].end), (1.0, 5.0))
        self.assertEqual([w["start"] for w in stretch[0].words], [1.2, 1.6])

    def test_a_line_cut_by_the_edges_is_trimmed(self):
        stretch = lyrics.cut_stretch([seg(8.0, 12.0, "cut at the start"), seg(34.0, 40.0, "cut at the end")], 10.0, 27.0)
        self.assertEqual([(s.start, s.end) for s in stretch], [(0.0, 2.0), (24.0, 27.0)])


class LyricsFileTests(unittest.TestCase):
    def test_lines_without_times_are_spread_evenly(self):
        out = lyrics.from_text("one\n\n# comment\ntwo\nthree\nfour", 20.0)
        self.assertEqual([s.text for s in out], ["one", "two", "three", "four"])
        self.assertEqual([s.start for s in out], [0.0, 5.0, 10.0, 15.0])

    def test_timed_lines_are_used_as_given(self):
        out = lyrics.from_text("0:04 first line\n0:08.5 second\n[12] third", 20.0)
        self.assertEqual([(s.start, s.text) for s in out], [(4.0, "first line"), (8.5, "second"), (12.0, "third")])
        self.assertEqual(out[0].end, 8.5)

    def test_empty_file(self):
        self.assertEqual(lyrics.from_text("\n \n# only a comment", 20.0), [])


class GetLyricsTests(unittest.TestCase):
    def test_listens_to_the_song_and_keeps_the_title_stretch(self):
        heard = WindowTests.SONG
        got = lyrics.get_lyrics(spec(), Path("cache"), "small", 27.0, finder=lambda t, a, c: Path("song.m4a"), listener=lambda p, c, m: heard)
        self.assertEqual((got.title, got.artist, got.window_start), (TITLE, "Prinz", 9.0))
        self.assertEqual(got.segments[0].text, "do they let you hear me in heaven")
        self.assertEqual(got.segments[0].start, 1.0)
        self.assertTrue(any("check the spelling" in n for n in got.notes))
        self.assertEqual(json.loads(got.to_json())["segments"][0]["text"], "do they let you hear me in heaven")

    def test_a_note_when_the_title_line_is_not_heard(self):
        got = lyrics.get_lyrics(spec(), Path("c"), "small", 27.0, finder=lambda t, a, c: Path("s.m4a"), listener=lambda p, c, m: [seg(2.0, 5.0, "unrelated words")])
        self.assertTrue(any("title line was not heard" in n for n in got.notes))

    def test_your_own_file_replaces_listening(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "l.txt"
            path.write_text("line a\nline b\nline c", encoding="utf-8")
            got = lyrics.get_lyrics(spec(), Path(tmp), lyrics_file=path, finder=lambda *a: self.fail("must not search"))
        self.assertEqual(got.lines, ["line a", "line b", "line c"])
        self.assertIn("your", got.source)

    def test_clear_errors(self):
        with self.assertRaises(lyrics.LyricsError) as ctx:
            lyrics.get_lyrics(spec(name="No Quotes Here"), Path("c"))
        self.assertIn("does not name a song", str(ctx.exception))
        with self.assertRaises(lyrics.LyricsError) as ctx:
            lyrics.get_lyrics(spec(), Path("c"), finder=lambda *a: None)
        self.assertIn("could not find the song", str(ctx.exception))
        with self.assertRaises(lyrics.LyricsError):
            lyrics.get_lyrics(spec(), Path("c"), finder=lambda *a: Path("s"), listener=lambda *a: [])
        with self.assertRaises(lyrics.LyricsError):
            lyrics.get_lyrics(spec(), Path("c"), lyrics_file=Path("/no/such/file.txt"))


class PlanExcerptTests(unittest.TestCase):
    CUTS = [float(t) for t in range(0, 600, 7)]

    def test_one_excerpt_from_each_part_in_time_order(self):
        picks = montage.plan_excerpts(self.CUTS, 600.0, 8, 3.4)
        self.assertEqual(len(picks), 8)
        starts = [p.start for p in picks]
        self.assertEqual(starts, sorted(starts))
        width = (600 * (1 - montage.SKIP_END) - 600 * montage.SKIP_START) / 8
        for i, p in enumerate(picks):
            lo = 600 * montage.SKIP_START + i * width
            self.assertTrue(lo <= p.start <= lo + width, (i, p.start))
            self.assertEqual(p.length, 3.4)

    def test_intro_and_outro_are_skipped(self):
        picks = montage.plan_excerpts(self.CUTS, 600.0, 8, 3.4)
        self.assertGreaterEqual(picks[0].start, 600 * montage.SKIP_START)
        self.assertLessEqual(picks[-1].start + 3.4, 600 * (1 - montage.SKIP_END) + 3.4)

    def test_a_shot_long_enough_is_preferred(self):
        cuts = [0.0, 40.0, 41.0, 60.0, 100.0]
        picks = montage.plan_excerpts(cuts, 120.0, 1, 3.0)
        self.assertEqual(picks[0].start, 60.0)  # the shot at 41 s is long enough too, but 60 s is nearer the middle

    def test_no_cuts_means_even_spacing(self):
        picks = montage.plan_excerpts([], 300.0, 4, 3.0)
        self.assertEqual(len(picks), 4)
        self.assertEqual(len({p.start for p in picks}), 4)

    def test_a_video_too_short_is_an_error(self):
        with self.assertRaises(montage.MontageError):
            montage.plan_excerpts([], 20.0, 8, 3.4)

    def test_dark_excerpts_move_to_the_next_bright_shot(self):
        picks = [montage.Excerpt(10.0, 3.0), montage.Excerpt(50.0, 3.0)]

        def measure(src, at):
            return {11.5: 1.0, 51.5: 90.0, 33.5: 80.0}.get(round(at, 1), 80.0)

        out = montage.drop_dark(Path("x"), picks, [10.0, 30.0, 50.0], 120.0, measure)
        self.assertEqual([p.start for p in out], [30.0, 50.0])

    def test_scene_times_are_read_from_ffmpeg_output(self):
        stderr = "[Parsed_showinfo] n: 0 pts: 1 pts_time:3.5 pos: 1\n[Parsed_showinfo] n: 1 pts_time:12.04 x\nnoise\n[Parsed_showinfo] pts_time:3.5 again"
        self.assertEqual(montage.scene_times(Path("x"), runner=lambda cmd: stderr), [3.5, 12.04])


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
class RealStitchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.src = self.tmp / "long.mp4"
        # 60 s of video with a hard cut every 6 s
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=15:duration=60", "-vf",
             "hue=h=t*60", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "15", str(self.src)],
            check=True,
        )

    def probe(self, path):
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration", "-of", "json", str(path)], capture_output=True, text=True).stdout
        return json.loads(out)

    def test_stitch_makes_one_clip_of_the_right_length_with_silent_audio(self):
        picks = [montage.Excerpt(5.0, 2.0), montage.Excerpt(20.0, 2.0), montage.Excerpt(40.0, 2.0)]
        out = montage.stitch(self.src, picks, self.tmp / "story.mp4")
        info = self.probe(out)
        self.assertAlmostEqual(float(info["format"]["duration"]), 6.0, delta=0.4)
        self.assertEqual(sorted(s["codec_type"] for s in info["streams"]), ["audio", "video"])
        loud = subprocess.run(["ffmpeg", "-i", str(out), "-af", "volumedetect", "-vn", "-f", "null", "-"], capture_output=True, text=True).stderr
        self.assertIn("mean_volume: -91", loud)  # silence

    def test_make_story_clip_end_to_end(self):
        story, picks = montage.make_story_clip(self.src, self.tmp / "s.mp4", 8.0, 4, cuts=[float(t) for t in range(0, 60, 6)])
        self.assertEqual(len(picks), 4)
        self.assertAlmostEqual(float(self.probe(story)["format"]["duration"]), 8.0, delta=0.5)

    def test_a_failed_ffmpeg_is_a_montage_error(self):
        with self.assertRaises(montage.MontageError):
            montage.stitch(self.src, [montage.Excerpt(5.0, 2.0)], self.tmp / "o.mp4", runner=lambda cmd: (_ for _ in ()).throw(montage.MontageError("boom")))


class EnglishFirstTests(unittest.TestCase):
    def found(self, **kw):
        base = dict(vid="a", title="Final goodbye scene", duration=90.0, views=1_000_000, channel="Some Channel", query="final goodbye scene")
        base.update(kw)
        return Found("youtube", base["vid"], f"https://www.youtube.com/watch?v={base['vid']}", base["title"], base["channel"], base["duration"], base["views"], query=base["query"])

    def test_other_languages_and_regions_are_marked_down(self):
        clean = self.found()
        for title, channel in (
            ("Goodbye Emotional Scene | Netflix India", "Netflix India"), ("Final goodbye scene Hindi", "X"), ("Adiós escena final español", "X"),
            ("Final goodbye scene", "Bollywood Clips"), ("Последняя сцена прощания", "X"), ("最后的告别场景", "X"), ("Final goodbye scene eng sub", "X"),
        ):
            with self.subTest(title=title):
                self.assertGreater(sourcing.score(clean), sourcing.score(self.found(vid="f", title=title, channel=channel)) + 5)

    def test_plain_english_titles_are_not_marked(self):
        for title in ("Final goodbye scene", "The Indiana Jones goodbye scene", "Thailand trip scene"):
            self.assertFalse(sourcing.foreign(title) and title != "Thailand trip scene", title)

    def test_a_known_language_that_is_not_english_is_marked_down(self):
        spanish = self.found(vid="s")
        spanish.language = "es"
        english = self.found(vid="e")
        english.language = "en-US"
        self.assertGreater(sourcing.score(english), sourcing.score(spanish) + 5)

    def test_inspection_skips_non_english_videos(self):
        def inspector(item):
            item.language = "hi" if item.id == "hi" else "en"
            item.height = 1080
            return item

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        got = []

        def downloader(item, folder, max_bytes):
            got.append(item.id)
            (folder / f"{item.id}.mp4").write_bytes(b"x")
            return [folder / f"{item.id}.mp4"]

        results = [self.found(vid="hi", views=9_000_000), self.found(vid="en", views=1_000_000)]
        with self.assertLogs("campaign_to_video.sourcing", level="WARNING") as logs:
            sourcing.find_footage(spec(), tmp, 1, searcher=lambda q, p, n: results, downloader=downloader, inspector=inspector)
        self.assertEqual(got, ["en"])
        self.assertTrue(any("only English" in line for line in logs.output))

    def test_searches_ask_for_us_results(self):
        seen = []
        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            sourcing.youtube_search("x", 3, runner=lambda cmd: seen.append(cmd) or "")
        self.assertIn("US", seen[0])
        with mock.patch.object(sourcing, "_BROWSER_UA", "ua"), mock.patch("urllib.request.urlopen") as op:
            op.return_value.__enter__.return_value.status = 200
            op.return_value.__enter__.return_value.read.return_value = b"<html>"
            sourcing._ddg_lite("query")
            data = op.call_args[0][0].data.decode()
        self.assertIn("kl=us-en", data)


class MontageSourcingTests(unittest.TestCase):
    def test_montage_queries_name_english_shows(self):
        queries = sourcing.montage_queries(spec())
        self.assertTrue(queries and all("compilation" in q or "scenes" in q for q in queries))

    def test_long_compilations_beat_short_scenes_in_montage_mode(self):
        long_video = Found("youtube", "l", "https://www.youtube.com/watch?v=l", "Max Mayfield emotional scenes compilation", "Fan", 480.0, 100_000, query="max mayfield emotional scenes")
        short = Found("youtube", "s", "https://www.youtube.com/watch?v=s", "Max Mayfield emotional scenes", "Fan", 40.0, 100_000, query="max mayfield emotional scenes")
        self.assertEqual(sourcing.score(short, min_seconds=sourcing.MONTAGE_MIN_SECONDS, montage=True), -float("inf"))  # under the 90 s floor
        self.assertGreater(sourcing.score(long_video, min_seconds=sourcing.MONTAGE_MIN_SECONDS, montage=True), 0)
        self.assertLess(sourcing.score(long_video), sourcing.score(long_video, montage=True))  # "compilation" costs nothing in montage mode

    def test_find_footage_montage_uses_youtube_and_montage_queries(self):
        seen = {}

        def searcher(queries, providers, per_query):
            seen.update(queries=queries, providers=providers)
            return [Found("youtube", "l", "https://www.youtube.com/watch?v=l", "Max Mayfield emotional scenes compilation", "Fan", 480.0, 100_000, query=queries[0])]

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            sourcing.find_footage(
                spec(), tmp, 1, montage=True, searcher=searcher, inspector=lambda i: i,
                downloader=lambda item, folder, mb: [(folder / "l.mp4").write_bytes(b"x") and None or folder / "l.mp4"],
            )
        self.assertEqual(seen["providers"], ["youtube"])
        self.assertEqual(seen["queries"], sourcing.montage_queries(spec()))


class AutoMontageTests(unittest.TestCase):
    def args(self, **kw):
        ns = mock.Mock(montage="auto", footage_dir=None, no_find=False)
        for k, v in kw.items():
            setattr(ns, k, v)
        return ns

    def test_when_a_montage_is_used(self):
        self.assertTrue(auto.montage_wanted(self.args(), spec(), "sound_edit"))
        self.assertFalse(auto.montage_wanted(self.args(montage="off"), spec(), "sound_edit"))
        self.assertFalse(auto.montage_wanted(self.args(), spec(footage_links=["https://example.com/a.mp4"]), "sound_edit"))
        self.assertFalse(auto.montage_wanted(self.args(), spec(), "official_clip"))
        self.assertFalse(auto.montage_wanted(self.args(footage_dir=Path("x")), spec(), "sound_edit"))
        self.assertFalse(auto.montage_wanted(self.args(no_find=True), spec(), "sound_edit"))
        self.assertFalse(auto.montage_wanted(self.args(montage="on"), spec(provided_footage_only=True), "sound_edit"))
        self.assertTrue(auto.montage_wanted(self.args(montage="on"), spec(footage_links=["x"]), "official_clip"))


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
class MontageEndToEndTests(unittest.TestCase):
    def test_a_story_montage_with_lyric_captions(self):
        detail = {
            "id": CID, "name": f"Prinz '{TITLE}' Edits",
            "description": "Post emotional TV and film edits with goodbye scenes. Final goodbyes, losing someone. Official sound only.",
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
                self.assertTrue(kwargs.get("montage"))
                folder.mkdir(parents=True, exist_ok=True)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=480x270:rate=15:duration=140", "-vf", "hue=h=t*40",
                                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "15", str(folder / "compilation.mp4")], check=True)
                record = {"id": "vid1", "file": "compilation.mp4", "provider": "youtube", "url": "https://www.youtube.com/watch?v=vid1", "title": "Max emotional scenes compilation", "channel": "Fan", "licence": "not checked"}
                (folder / "sources.json").write_text(json.dumps([record]))
                return [record]

            song = [seg(3.0, 7.0, "soft intro"), seg(10.0, 14.0, "do they let you hear me in heaven", [{"start": 10.0 + i * 0.5, "end": 10.5 + i * 0.5, "word": w} for i, w in enumerate("do they let you hear me in heaven".split())]),
                    seg(14.0, 18.0, "i hope you know"), seg(18.0, 22.0, "i would give anything"), seg(22.0, 26.0, "to hear your voice")]
            out = io.StringIO()
            with mock.patch.object(sourcing, "find_footage", fake_find), mock.patch.object(lyrics, "find_song", lambda t, a, c: Path("song.m4a")), \
                    mock.patch.object(lyrics, "listen", lambda p, c, m: song), contextlib.redirect_stdout(out):
                code = cli.main([str(page), "--cache", str(root / "cache"), "--out", str(root / "out"), "--no-llm", "--no-transcribe", "--shots", "5", "--song-seconds", "20"])
            self.assertEqual(code, auto.EXIT_OK, out.getvalue())
            ready = root / "out" / "ready"
            videos = list(ready.glob("*.mp4"))
            self.assertEqual(len(videos), 1)
            info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(videos[0])], capture_output=True, text=True).stdout)
            self.assertAlmostEqual(float(info["format"]["duration"]), 20.0, delta=1.0)
            checklist = next(ready.glob("*.checklist.txt")).read_text()
            self.assertIn("HOW THIS VIDEO WAS MADE", checklist)
            self.assertIn("5 shots in time order", checklist)
            self.assertIn("by speech recognition", checklist)
            self.assertIn("silent on purpose", checklist)
            self.assertIn("compilation", checklist)
            plan = json.loads(next((root / "out" / "work").rglob("plan.json")).read_text())
            self.assertEqual(plan["hook_text"], "do they let you hear me in heaven")
            self.assertEqual((plan["start"], round(plan["end"])), (0.0, 20))


if __name__ == "__main__":
    unittest.main()
