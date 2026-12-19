# whop-campaign-to-video

Turn a Content Rewards campaign URL into a rule-checked vertical video file.

See `docs/workflow-spec.md` for the design and `data/` for the campaign research.

## Status

Phase 1: official-footage clips and sound edits. Output is files only.

## Requirements

- **Python** 3.9 or newer
- **Pillow** 11.3.0 (renders hook and caption frames)
- **ffmpeg and ffprobe** on the PATH
- **faster-whisper** 1.2.1 (optional, for `--transcribe`): `pip install "campaign-to-video[transcribe]"`

## Quick start: one command

Save the campaign page while you are logged in to contentrewards.com. Open the campaign, open the browser console, and run:

```javascript
copy(await (await fetch(location.href)).text())
```

Then, in a terminal, save it:

```bash
pbpaste > page.html
```

Run the tool on that file:

```bash
./campaign-to-video page.html
```

That is all you do. The page holds the whole brief, including the reference documents and rules that the site hides from visitors who are not logged in. The tool reads the campaign from the page, stops if it cannot be done safely, downloads the footage the brief provides, picks the best clips, builds the video, checks it against the rules, and puts the results in `out/ready/`:

- `<name>-<id>-1.mp4`: the finished video
- `<name>-<id>-1.txt`: the caption to paste
- `<name>-<id>-1.checklist.txt`: failed checks, things to confirm by hand, and a suggested posting time

Useful options: `-n 3` makes three videos from three different clips (a clip is not reused until the others are used). `--watermark logo.png` adds the brand logo when the brief requires one. `--footage-dir folder` uses your own clips and skips downloading. `--no-llm` skips the LLM. `--partial` goes on when the brief's documents are hidden (the video is marked unchecked). `--open` shows the first video in Finder.

A campaign URL also works (`./campaign-to-video "<url>"`), but then the site shows only the logged-out view, which hides the brief's documents. The tool stops and tells you to save the page. Add `--partial` to go on anyway.

Exit codes: 0 made and checked, 1 made but a check failed, 2 could not read the campaign, 3 brief blocked, 4 no usable footage, 5 saved page needed, 6 nothing made.

What it cannot do: private or limited links still need a manual download (put the clips in the folder it prints, then run the same command again). It never posts for you.

The commands below are the individual steps, for when you want control.

## Usage

```bash
PYTHONPATH=src python3 -m campaign_to_video make-video <campaign-url> \
  --footage clip.mp4 --transcript transcript.json --layout blur
```

- **Output:** `out/<campaign_id>/` holds `video.mp4`, `caption.txt`, `plan.json`, `spec.json`, `qa.json`.
- **Layout:** `--layout auto` (default) trims black bars baked into the picture, fills the frame when the picture is near 9:16, and otherwise fits it over a blurred copy. Use `crop` or `blur` to force one.
- **Overlays:** `--overlays auto` (default) skips our hook and captions when the brief or file name says the footage already has text ("Clips with Text"). Use `on` or `off` to force it.
- **Retention edits:** `--retention auto` (default) removes dead air (speech gaps over 0.7 s and silence before the first word) and adds a punch-in zoom every 2-3 seconds, with a deeper one about every 5-7 seconds. Captions follow the cut timeline. Footage that already has on-screen text is left alone. Cuts never take a clip below the brief's minimum length. Use `on` or `off` to force it.
- **Reach plan:** `--reach on` (default) adds up to two niche tags and one broad tag after the tags the brief requires, within a budget of 5 hashtags (`--max-hashtags`). It never adds tags the brief bans, repeats, or allows no others of. It also writes `reach.json` with target countries (from the brief, else US/UK/CA/AU; override with `--regions US,CA`) and the next three posting windows per time zone. The windows are general habits, not measured for your account.
- **Watermark:** when a brief requires a visible logo or watermark, QA fails until you supply it. Pass `--watermark logo.png` (a PNG with transparency is best). The logo stays on top for the whole clip, including over captions.
- **Watermark placement:** `--watermark-position auto` (default) uses the corner the brief names, else bottom-left, which keeps clear of the platform's button column. Also `--watermark-scale` (default 0.14 of the width) and `--watermark-opacity`. If the file is not given, the tool looks for the brief's named asset under `cache/footage/<id>/` and `assets/`.
- **Finding footage itself:** when a brief gives no footage (or with `--find`), the tool turns the brief into search phrases and searches for real footage. Everything is free and needs no key: YouTube search and searches inside official studio and streamer channels (Movieclips, Netflix, Warner Bros., Universal, Sony, Paramount, HBO, Prime Video and more) through yt-dlp, plus DuckDuckGo web search whose result pages are read for video links (YouTube, Vimeo, Dailymotion, direct files). Results are ranked by relevance, official channel, resolution (720p or better), views, length and search order. Videos that say they are AI-generated are skipped. Each video is inspected before it is downloaded. `--queries "a;b"` gives your own search phrases, `--no-find` turns it off. Briefs that say to use only the footage they provide are never searched. Every file used is listed in `sources.json` and on its checklist, with the licence marked as not checked.
- **Videos with no file link (Netflix Tudum):** pages such as `netflix.com/tudum/videos/<name>` stream their video with no download link. The tool opens the page in a headless Chrome (a private, temporary profile), presses the page's play button, and records the video while it plays, then saves it as MP4. This works like a "video downloader" browser extension. It runs in real time (a 2-minute trailer takes about 2.5 minutes). A black recording (video with DRM) is detected and refused. Only Tudum video pages are recorded, and only when Chrome is installed. The Tudum search is part of the finder.
- **Story montage for sound edits:** a sound edit with no footage in the brief is not one scene. The tool reads the song's name from the campaign name (for example `Artist 'Song Title' Edits`), finds the song on YouTube, listens to it with faster-whisper to get timed lyrics, and keeps the stretch that holds the title line. It then finds a long English-language compilation (for example one show or character), finds the shot changes, and cuts one shot from each equal part of the video in time order. No show or film is named in the searches: it looks for compilations of sad or emotional scenes from many TV series and movies, never reuses a source, and rejects single episodes, interviews and similar videos. The stretch of song starts in the quiet before the title line and ends just after a sung line, never in the middle of one. The montage gets the song's audio (faded at the end), the lyrics as captions (a caption never holds words from two lines), the first lyric line as the hook, and the usual checks. In the posting app, pick the official sound and set the original sound to zero. Options: `--silent` (no song audio), `--montage auto|on|off`, `--shots 8`, `--song-seconds 27`, `--lyrics-file lyrics.txt` (your own lines, optionally `0:04 line`). Lyrics from speech recognition can have spelling mistakes, and the checklist says so.
- **Guidelines feed the plan:** the house rules live in `guidelines/default.json` (English and US sources, real footage, 1080p or better, no burned-in subtitles, one movie or TV series per story, a compilation of scenes and not a reaction or review, 16:9 kept with no blur, captions inside the picture, the song's audio, end after a sung line). The plan step reads this file (`--guidelines FILE` for your own) and resolves it into rules stored in `plan.json`. Sourcing, the montage and the build only follow the plan; to change how videos are made, edit the guidelines. QA checks the plan's rules (`original_shape_kept`, `story_from_one_title`). One title is chosen by searching Wikipedia for films and TV series that fit the brief's theme, best known first, never reused for the campaign. When no compilation of any title passes the rules, the story is cut from 4 to 8 separate scenes of one title, ordered by episode number when the video titles give it, and otherwise by what they say (loss, goodbye, mourning). A source with a logo that stays in a corner is rejected, and so is one under 1080p. A source with subtitles burned into the picture is rejected, using the text reader built into macOS (needs the Xcode command line tools; if missing, the checklist says the check did not run).
- **English and American first:** search is asked for US results, and results in other languages or from regional channels (Hindi, Indian, Spanish, dubbed and so on) rank low or are skipped.
- **Real footage:** the tool never generates footage. It cannot tell AI footage from real by looking, so when a brief asks for real footage the checklist asks you to confirm it.
- **Clips with no speech:** when a long clip (over 40 seconds) has no usable speech, such as a music video, the tool starts the video at the loudest stretch instead of the quiet intro. It is a plain loudness measure, not an understanding of the song.
- **Speech filter:** with `--transcribe`, segments that look like music or noise are dropped. A clip with too little speech is treated as having none, and the hook comes from the brief's example caption instead.
- **Saved pages:** save the campaign page as described in the quick start and pass it with `--html page.html`.
- **Footage:** run `footage <url>` to list the brief's links (dry run, nothing is downloaded). Add `--yes` to download. Files go to `cache/footage/<campaign_id>/`. Then pass one to `--footage`.
- **Download support:** direct video links, Dropbox files and folders (zip, videos only), single Google Drive files, public Google Drive folders (needs `gdown`), and single YouTube videos (needs `yt-dlp`). YouTube channel, playlist and search links are refused because they could mean hundreds of files.
- **Drive folders:** the folder is listed, then up to `--files-per-folder` (default 6) video files are downloaded one by one with the usual size cap. Google limits downloads of popular files ("Quota exceeded"). The tool tries other files in the folder and reports the reason if none works.
- **Download tools:** `gdown` is in the project environment (`python3 -m venv --system-site-packages .venv && .venv/bin/pip install gdown==5.2.2`). The current `yt-dlp` needs Python 3.10 or newer, so it lives in its own environment (`python3.13 -m venv .venv-ytdlp && .venv-ytdlp/bin/pip install "yt-dlp[default]==2026.12.12"`). YouTube also needs a JavaScript runtime such as Deno or Node. `./campaign-to-video` uses these environments when they exist. YouTube changes often, so update `yt-dlp` if YouTube downloads start to fail.
- **Download safety:** HTTPS and a short host allow-list only, a size cap (`--max-mb`, default 1024), `--limit` links per run, ffprobe validation, and no archive extras kept.
- **Transcript:** pass `--transcript file.json` (Whisper-style JSON with `segments` and optional `words`), or add `--transcribe` to run local faster-whisper on the footage.
- **Whisper models:** `--whisper-model small` is the default. The model must already be in the local cache. The tool never downloads models. Transcripts are cached under `cache/transcripts/`.
- **LLM mode:** add `--llm` to fill gaps in the brief and write the plan. It uses **Qwen when its key is set, and falls back to Claude**. It also falls back when Qwen fails, answers without JSON, or gives a window or hook the brief cannot use. If no key is set, or every provider fails, the tool uses its rule-based steps and still makes the video.
- **LLM provider:** `--llm-provider auto` (default, or the `LLM_PROVIDER` variable) tries Qwen then Claude. Use `qwen` or `claude` to use only one. `plan.json` records which provider wrote the plan (`llm_provider`).
- **Check only:** add `--spec-only` to stop after extraction and routing.

Environment variables for `--llm`:

- `QWEN_API_KEY` (or `DASHSCOPE_API_KEY`) turns Qwen on. Defaults: the international DashScope endpoint and the `qwen-plus` model.
- `QWEN_BASE_URL` and `QWEN_MODEL` change those defaults, for example for a key from the China region. `QWEN_BASE_URL` alone also works for a local endpoint that needs no key.
- `ANTHROPIC_API_KEY` turns Claude on. `CLAUDE_MODEL` is optional (default `claude-sonnet-5-5`).
- Keys are read from the environment only. They are never written to files or logs.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## Claude-driven runs

`./campaign-agent <campaign link or saved page>` reads the brief, asks Claude (Sonnet 5.5, your own plan, no API key) for one small plan, and runs the pipeline with that plan. Claude is asked again only when the run fails, at most twice. Usage is capped at $0.30 a campaign (`--budget`), and the plan is kept, so a rerun costs nothing unless it fails (`--replan` asks again). Work is in `~/campaign-runs/<campaign>/`.

Add `--planner local` to use a model in Ollama instead of Claude (`--local-model`, default `gemma4:12b-it-q4_K_M`). It costs no Claude usage, keeps its own plan and videos (`plan-local.json`, `out-local/`), and knows fewer titles than Claude.

```bash
./campaign-agent page.html --planner local
```

With a local run the model also takes part in each step: it screens search results, looks at frames of each source and of the final video, changes the title list when one fails, and writes where it is. It can only reorder and reject, never relax the rules. `--advisor` turns this on for a Claude run too, `--no-advisor` turns it off.

```bash
./campaign-agent --status
```

If YouTube asks to "sign in to confirm you're not a bot", `--youtube-login chrome` retries with your browser's YouTube login. It is off by default, used only after a refusal, and never written to a file. YouTube can limit an account that downloads a lot, so a spare account is safer.

Claude gets no tools: it can only fill known plan fields, so text from a web page cannot make it run anything. It does not write new code; what a brief needs and the tool lacks is listed as "not done". A brief hidden behind a login needs a page you saved.
