# Workflow spec: campaign URL to video

Status: draft v0.1. Based on 50 sampled campaigns and 13 linked briefs (see `data/`).

## Goal

Input: one Content Rewards campaign URL. Output: one finished vertical video, a caption, and a compliance report.

**Principles**
- **Cheap first:** use code and ffmpeg for everything that is deterministic.
- **LLM only for judgement:** extraction, strategy and script. Cache every result per campaign.
- **Hook first:** every video earns attention in 3 seconds and keeps it.
- **Never publish blind:** a rule check runs before output.

## Pipeline

```
URL -> 1 Ingest -> 2 Extract -> 3 Route -> 4 Source -> 5 Plan -> 6 Build -> 7 QA -> output
```

### 1. Ingest (no LLM)
- Open the campaign page in a logged-in browser session.
- Read the embedded campaign JSON: name, payout, platforms, brief, guidelines, reference links.
- Fetch every reference link: Google Docs (`/mobilebasic`), Notion, Drive and Dropbox listings, creator-brief pages.
- Store raw text in `cache/<campaign_id>/raw/`.

### 2. Extract brief (Qwen)
Turn raw text into one `CampaignSpec` JSON. Fields:

| Group | Fields |
|-------|--------|
| Money | cpm, min_payout, max_payout, budget, bonus |
| Format | allowed_formats, min_len, max_len, aspect, platforms |
| Source | footage_links, allowed_sources, sound_required, ai_policy |
| Caption | required_text, required_hashtags, tags, disclosure, cta, banned_words |
| Audience | tier1_percent, language, engagement_floor |
| Account | warmup, bio_link, dedicated_account, retention_days |
| Hooks | stated_hook_rules, example_hooks |
| Flags | needs_face, needs_app_access, non_english, thin_brief |

Rules: copy facts only. Mark unknown fields `null`. Never guess.

### 3. Route (code)
Pick one archetype from the spec.

| Archetype | v1 support |
|-----------|-----------|
| A. Official-footage clip | Yes |
| B. Sound edit | Yes |
| C. Slideshow | Phase 2 |
| D. AI video (brand tool) | Phase 3 |
| E. App-demo UGC | Phase 3, needs app footage |

Stop with a clear reason when a flag blocks automation: `needs_face`, `needs_app_access`, `non_english`, or `thin_brief` without a linked doc.

### 4. Source (mostly code)

**Provided footage (A, B)**
- Download only from the links in the brief. Respect "official assets only".
- Transcribe with local Whisper. Detect scenes with ffmpeg or PySceneDetect.
- Score candidate moments (see step 5).

**No footage given**
- Prefer sources the brief allows. Never use sources the brief bans.
- Sound edits: use the official sound. Take footage from the allowed categories.
- If no legal source exists, stop and report. Do not improvise.

### 5. Plan (Claude, one call)
Input: `CampaignSpec` plus transcript and scene list. Output: `VideoPlan` JSON.

- **Moment choice:** pick one strong moment. Beast Games briefs say "one angle per clip".
- **Hook (0–3s):** write the hook text and choose the opening frame. See hook library below.
- **Structure:** list shots with start, end and purpose. Cut every 1–3 seconds.
- **On-screen text:** one-line hook, then word-by-word captions.
- **Caption:** includes required text, disclosure, tags and CTA in the stated order.
- **Hashtags:** required tags first, then 1 broad and 2 niche tags.
- **Variants:** return 3 hook variants. Build the top one. Keep the others for tests.

### 6. Build (no LLM)
- Cut and reframe to 9:16 with ffmpeg.
- Burn captions: word-by-word, key words highlighted.
- Add the hook text overlay in the first frame.
- Add required elements: logo, CTA card, bumper, official sound.
- Export HD, H.264, with clear audio.

### 7. QA (code, then small LLM check)
Run a checklist from the `CampaignSpec`:

- Length within limits. Aspect 9:16.
- Required caption text, tags and disclosure present and in order.
- Banned words absent in caption, on-screen text and transcript.
- Footage hash matches the approved folder. Sample videos not reused.
- CTA shown on screen when required.
- Spelling check of burned captions.
- Hook present within 3 seconds (frame 0–3s has text or a strong motion peak).

Fail means fix and rebuild once. A second fail means stop and report.

## Hook library (first 3 seconds)

- **Result first:** open on the most surprising moment.
- **Claim:** bold text such as "Nobody talks about this…".
- **Question:** direct question tied to the clip.
- **Curiosity gap:** "Watch the window" style prompts that the video pays off.
- **Pattern interrupt:** zoom, cut or sound hit at 0.5–1s.

Rules: never promise what the video does not show. Briefs reject bait.

## Retention tactics

- Cut or change visual every 1–3 seconds.
- Reset attention every 5–8 seconds: zoom, text change, sound hit.
- Place the CTA before the final reveal, never at the very start.
- Loop the last frame into the first for replays.
- Keep clips short: 15–35 seconds unless the brief says otherwise.

## Reach

- **Audience:** English captions. Most briefs need 40–50% from US, UK, CA, AU, NZ or EU.
- **Hashtags:** required first, then 1 broad, 2 niche.
- **Timing:** post in US and UK evening windows.
- **Disclosure:** add the required label (#Ad, partner tag, AI label).
- **Learning loop (phase 3):** log views per hook style and feed the best styles into the planner.

## Cost model

| Step | Tool | Cost |
|------|------|------|
| Ingest, route, build, QA | code, ffmpeg, local Whisper | free |
| Extract | Qwen | low, once per campaign |
| Plan | Claude | one call per video |
| QA language check | Qwen | low |

Target: under one LLM call set per video after the first run. Reuse `CampaignSpec` across videos of one campaign.

## Phases

1. **Phase 1:** archetypes A and B, QA checklist, CLI `make-video <url>`.
2. **Phase 2:** slideshows, hook variants, analytics log.
3. **Phase 3:** AI video, app-demo support, learning loop, optional upload.

## Out of scope for v1

- Posting and account management.
- Face-on-camera content.
- Non-English campaigns.
- Campaigns that need app access.

## Open questions

- **Stack:** default is Python with ffmpeg. Confirm, or choose Rust.
- **Upload:** produce files only, or also post?
- **Footage rights:** downloading from Drive and YouTube follows each brief. Confirm you accept this per campaign.
- **Sounds:** official sounds sit inside TikTok and Instagram. Decide how to add them (manual step or in-app).
- **Models:** which Qwen host (local or API)?

## Suggested repo layout

```
src/campaign_to_video/
  ingest/   extract/   route/   source/   plan/   build/   qa/
tests/
data/          # research samples
docs/          # this spec
cache/         # per-campaign raw text, specs, plans
```

Each module ships with matching tests and mock fixtures. No live HTTP in tests.
