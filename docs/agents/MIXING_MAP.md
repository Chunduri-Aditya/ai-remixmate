# Mixing map

*Agent map of the mixing side of AI RemixMate: how a song becomes analysis, how two or more songs become a mastered mix, and where each step lives. As of 72e2368. Every cited path and `path::symbol` is checked against the tree by `tests/test_agent_docs.py`; whether a sentence about the code is true is a review job, and where this file and the code disagree, the code wins.*

## How to use this map

- The live engine is `scripts/core/dj_engine.py` with its planner in `scripts/core/dj_analysis.py`. The classic engine under `scripts/core/classic_engine/` is frozen reference code. `dj.mixing_engine` in `config.yaml` picks one per job (`current` today); see "Engine selection and the classic engine".
- Start from "End to end flow", find the hop you need, then jump to its section. Each section names the function that owns a step, the data it reads and writes, and the traps.
- Before fixing anything that looks wrong, look for its id in `docs/agents/BACKLOG.md`. Problems are cited here as ids (MX, OPS, DOC, UI) plus a few words; the backlog holds the evidence and a fix sketch.
- Commands, recipes, gotchas and design decisions live in `DEVELOPING.md`. Music theory lives in `docs/DJ_THEORY.md`. The hosted deployment ledger lives in `app/STATUS.md`. None of that is restated here.
- Numbers in this file are code constants or config values unless they carry "(as of 72e2368, `command`)".

## End to end flow

One two song remix, `POST /dj-remix`, on the current engine. The chain and preview variants differ at the hops noted in "Rendering" and "Job lifecycle".

| Hop | Function | What happens | Writes |
|---|---|---|---|
| 1 | `scripts/api/routers/remix.py::dj_remix` | Validates `scripts/api/schemas.py::DJRemixRequest`; `scripts/api/routers/_helpers.py::_check_job_cap`, then `scripts/api/routers/_helpers.py::_require_song` per song, then `scripts/api/routers/remix.py::_confine_beat_path` for a bridge beat file | nothing |
| 2 | `scripts/api/jobs.py::create_job` | Stamps `meta.user_id`, `meta.song_a`, `meta.song_b`, `meta.request`; emits `job_created` | a row in `data/jobs.db` (or Postgres) |
| 3 | `scripts/api/jobs.py::submit_job` | Repeats the cap under the lock, queues the task on the worker pool | FAILED row on refusal (429) |
| 4 | `scripts/api/task_modules/remix.py::task_dj_remix` | Calls `scripts/api/task_modules/remix.py::_resolve_engine` for the analyse, plan, render and master callables | nothing |
| 5 | `scripts/core/audio_source.py::load_source_audio` | `full.wav`, else `full_enhanced.wav`, else the sum of whatever stems exist; mono, 44100 Hz, capped at `remix.max_song_seconds` via `scripts/api/task_modules/remix.py::_max_song_seconds` | nothing |
| 6 | `scripts/core/dj_analysis.py::analyze_structure` | Fresh analysis of the loaded audio; the cached `meta.json` is never read here | nothing |
| 7 | `scripts/core/dj_analysis.py::plan_transition` | Builds `scripts/core/dj_analysis.py::TransitionPlan` | nothing |
| 8 | `scripts/core/spectral_matching.py::apply_spectral_matching` | May move `plan.entry_bar_b` and `plan.entry_time_b` when `dj.spectral_matching` is on | nothing |
| 8b | `task_dj_remix` bridge beat | `bridge_beat_mode` `auto`: `scripts/core/beat_synth.py::render_beat` at `plan.bpm_a` for `max(4, plan.transition_bars)` bars; `file`: `scripts/api/task_modules/remix.py::_user_beat_file` then `librosa.load`; `none` means no beat. Either branch swallows every exception, renders without the beat and finishes DONE; only `result.bridge_beat` (`auto:failed(...)`, `file:failed(...)`) says so | nothing |
| 9 | `scripts/api/task_modules/remix.py::_should_use_stem_blend` | Stems on disk for both songs and `0.5 * harmonic_score + 0.5 * spectral match score` (or `harmonic_score` alone) at or above `dj.transition_confidence_threshold` picks the stem path; a negative `harmonic_score` (the -1.0 not computed sentinel) skips it | nothing |
| 10 | `scripts/core/dj_engine.py::DJEngine.render_stem_blend` or `scripts/core/dj_engine.py::DJEngine.render` | Produces the full mono mix | nothing |
| 11 | `scripts/core/spectral_sync.py::apply_spectral_sync` | Multiband EQ over the transition window on the rendered array | nothing |
| 12 | `scripts/core/mastering.py::master_mix` | LUFS normalise to `audio.target_lufs`, true peak limit, up to 3 make up passes, `QualityReport` | nothing |
| 13 | `scripts/api/task_modules/remix.py::_fade_out_tail` | 3 s fade, only when song B was cut at the load cap; it runs before the mastering step | nothing |
| 14 | `task_dj_remix`, `scripts/api/task_modules/remix.py::_write_mix_credits` | Writes the mix as mono PCM_24 plus `CREDITS.txt` and `manifest.json` | `outputs/<uid>/dj_<sid>/` |
| 15 | `scripts/core/spectral_matching.py::record_render` | Stores the render's spectral info for later feedback learning | `data/spectral_match_history.json` |
| 15b | `task_dj_remix` transition score | `scripts/core/music_intelligence.py::compute_transition_score` on the two `music_vector`s into the `ts_*` result fields, inside `except Exception: pass`, so a DONE result can lack them with no log line | nothing |
| 16 | `scripts/api/task_modules/remix.py::_sweep_user_mixes` | Retention sweep of the caller's `outputs/<uid>/`; `scripts/api/jobs.py::mark_expired` sets `result.expired = True` on the swept sessions' jobs, and Mix Vault (`frontend/src/pages/MixVault.tsx`) hides those jobs | deletes old session dirs, updates job rows |
| 17 | inner `_wrapper` of `submit_job` | DONE, progress 1.0, relativized result, `job_completed` over SSE | job row |

Analysis that is cached for the UI and scoring (`meta.json`, `analysis.json`) is a separate flow; see "Analysis".

## Job lifecycle

Owner: `scripts/api/jobs.py`. `DEVELOPING.md` "Key design decisions" (Job store, SSE) and "Gotchas" (progress units, status spelling, two enum spellings in `data/jobs.db`) cover the design; this is the hop list.

1. Route validates, then `_check_job_cap` counts the caller's active jobs through `scripts/api/jobs.py::list_jobs` (in memory, scoped to the current user) and `scripts/api/jobs.py::_is_active`. Not atomic; its docstring says so.
2. `create_job` stamps `meta.user_id` because executor threads do not inherit contextvars.
3. `submit_job` repeats the cap under `_lock` against `_MAX_ACTIVE_JOBS`. A refusal marks the job FAILED and raises 429, so a refused submit still leaves a FAILED row. Otherwise the id goes into `_queued` and `_wrapper` goes to `_executor` (`ThreadPoolExecutor`, `max_workers=2`).
4. `_wrapper` drops the id from `_queued`, returns if cancelled or purged before start, sets the owner as current user, marks RUNNING, calls `fn(job_id=job_id, **kwargs)`.
5. The task reports with `scripts/api/jobs.py::update_job`: progress clamped to 0..1, `eta_sec` by linear extrapolation, absolute paths scrubbed from `message` and `error` (`scripts/api/jobs.py::_scrub`), `result` relativized (`scripts/api/jobs.py::_relativize_result`), row written, SSE frame emitted.
6. Return sets DONE; an exception sets FAILED with the scrubbed error. A purged owner (account deletion) skips persistence and deletes `outputs/<uid>/` again (`scripts/api/jobs.py::_discard_purged_output`). A cancelled id skips persistence.

Persistence and reads:
- `scripts/api/jobs.py::_get_conn` goes through `scripts/core/db.py` to SQLite at `data/jobs.db`, or Postgres when `DATABASE_URL` is set. One row per job, `result_json` and `meta_json` as JSON text.
- `scripts/api/jobs.py::_load_from_db` runs at import time and only reads the newest 500 rows. `scripts/api/jobs.py::fail_orphaned_jobs`, called once by the API's lifespan startup, rewrites every RUNNING or PENDING row of the previous run to FAILED. `tests/conftest.py` redirects the data dir through `REMIXMATE_DATA_DIR` and drops `DATABASE_URL`.
- Filtered `list_jobs` reads the database; unfiltered reads memory. `GET /jobs/{id}` and `DELETE /jobs/{id}` read memory only (`scripts/api/routers/jobs.py::_owned_job`), so an old job can be listable with a filter yet 404 by id.

Two wire shapes for one job: REST uses `scripts/api/jobs.py::job_to_response` into `scripts/api/schemas.py::JobResponse` (`job_type`, progress 0..1, epoch floats, `eta_sec`, `meta` without `user_id`). SSE uses `scripts/api/jobs.py::_job_to_response_dict` (`type`, progress 0..100, ISO strings, `meta`, no `eta_sec`). Both uppercase status and map `done` to `COMPLETED` (`scripts/api/jobs.py::_norm_status`).

SSE: `scripts/api/main.py::lifespan` registers `_sync_emit`, which schedules `scripts/api/routers/events.py::SSEBroadcaster.broadcast` on the serving loop. A job frame goes only to queues whose user equals `meta.user_id`; frames without `meta` go to everyone. A full client queue is dropped and its stream ends. Event type comes from the stored status: `done` gives `job_completed`, `failed` gives `job_failed`, `cancelled` gives `job_cancelled`, else `job_updated`.

Cancellation: `scripts/api/jobs.py::cancel_job` (`DELETE /jobs/{job_id}`) sets CANCELLED at once for PENDING and RUNNING. A PENDING job never runs. Remix, chain and preview poll `scripts/api/jobs.py::is_cancelled` between their steps and once more before anything is written; the step under way runs to its end first. Later `update_job` progress calls on a cancelled job do nothing.

Job types: `scripts/api/schemas.py::JobType` holds `download`, `dj_remix`, `separate`, `analyze`. Nothing in `scripts/` creates `download` or `separate` jobs; keep the values, because legacy rows with them must still validate for `GET /jobs`. `meta` tells jobs apart:

| JobType | Distinguishing `meta` | Route |
|---|---|---|
| `dj_remix` | `song_a`, `song_b`, `request` | `POST /dj-remix` |
| `dj_remix` | `song_a`, `song_b`, `preview: true`, `request` | `POST /dj-remix/preview` |
| `dj_remix` | `songs`, `n`, `request` | `POST /dj-chain` |
| `dj_remix` | `type: "instrument_lab"`, `songs`, `mode` | `POST /instrument-lab` |
| `analyze` | `song`, `key_profile`, no `type` | `POST /analyze` |
| `analyze` | `type` in stem split, compress, analyze missing, scan broken, calibrate, initialize, index rebuild, CLAP index, generative | stems, library, analysis, generative routers |

There is no `dj_chain` job type; a chain is `dj_remix` with `meta.songs`. `meta.request` is `req.model_dump(mode="json")` with the bridge beat path confined; REST and SSE both send it.

Result fields to keep stable (the frontend and retention read them): `output` (relative `<uid>/<dir>/<file>`), `session_id` (bare 8 hex id), `stream_url` (served by `scripts/api/routers/library.py::stream_output` from the caller's own outputs dir), `engine`, `tempo_ratio` (the plan's `tempo_shift_ratio`, `bpm_a / bpm_b`), `warnings` (plain sentences, `[]` when nothing stands out: a two song mix gets those of `scripts/core/dj_analysis.py::mix_warnings`, `scripts/core/dj_analysis.py::speed_warnings` and `scripts/core/dj_analysis.py::beat_warnings`, a chain only the last two kinds, a preview none), `pitch_shift` (semitones B was moved by, 0 outside the stem path), `lufs`, `peak_dbfs`, `quality_passed`, `quality_notes`, `timeline` (`scripts/api/task_modules/remix.py::_transition_timeline`), `credits`, `stem_blend` (false when no stem file loaded and the engine fell back to the plain crossfade; the classic engine still reports the gate). `POST /dj-remix/feedback` (`scripts/api/routers/remix.py::dj_remix_feedback`) finds a session through `scripts/api/routers/remix.py::_owns_session`, which accepts `dj_<id>` or bare `<id>` dirs only, so chains cannot take feedback. Its context comes from the request stored in `meta.request` (`scripts/api/routers/feedback.py::_context_from_job`).

Retention: `scripts/core/mix_retention.py::sweep_dir` treats every immediate subdirectory of `outputs/<uid>/` as a session (`dj_`, `chain_`, preview `<sid>`, `beat_`, `lab_`, `gen_`). Pass one removes dirs older than `retention.mix_max_age_days`; pass two keeps the newest `retention.mix_max_count`. Callers: `_sweep_user_mixes` after every render (unless `retention.sweep_after_render` is false), `scripts/api/main.py::_retention_sweep_loop` every `retention.sweep_interval_hours`, and `POST /library/mixes/sweep` (dry run by default). `mark_expired` writes `result.expired = True` and keeps the row, so any job list must filter on that field or it shows dead download links. Traps: previews and uploaded beats count toward the cap, so heavy previewing evicts full mixes; a queued remix whose `beat_` dir was swept renders without the beat; `mark_expired` is not scoped by user. `scripts/core/mix_retention.py::sweep_all_users` skips folders named like a session at the top of `outputs/` (renders from before per user folders), so those are never cleaned up.

## Analysis

Two separate analysis paths exist and they never share results:

- Cached analysis, `scripts/core/analysis_pipeline.py::run_song_analysis`: writes `meta.json` and `analysis.json` into `library/<song>/` and upserts the similarity index. Feeds Library Atlas, cue export, `/compatibility`, `/recommend`, `/library/similar` and setlist planning.
- Render analysis, `scripts/core/dj_analysis.py::analyze_structure` called from the remix tasks on the loaded (capped) audio with no `key_profile` and no `stems_dir`. Editing `meta.json` or `analysis.json` never changes a render.

Entry points to the cached path:

| Entry | Handler | Task | Notes |
|---|---|---|---|
| `POST /analyze?key_profile=` | `scripts/api/routers/analysis.py::analyze_song` (job cap, no operator gate, DOC-01) | `scripts/api/task_modules/analysis.py::task_analyze` | ANALYZE job |
| `POST /library/analyze-missing` | `scripts/api/routers/library.py::analyze_missing` (operator) | `scripts/api/task_modules/analysis.py::task_analyze_missing` | songs where `has_analysis` is false, or all with `force` |
| Operator ingest | `scripts/download.py::ingest_track` with `auto_analyze=True` | inline | |
| `remixmate add FILE` | `scripts/core/local_ingest.py::add_song` | inline | a local file; the song is kept when the analysis fails |
| `POST /compatibility` | `scripts/api/routers/analysis.py::check_compatibility` | synchronous | analyses a song as a side effect when `has_analysis` is false |
| `GET /analysis/v1/{name}/structure` | `scripts/api/routers/analysis.py::song_structure_v1` | synchronous | calls `analyze_structure` on the full track once per song file; repeats come from memory (`scripts/api/routers/analysis.py::_song_structure`) |

Inside `run_song_analysis`:

1. `scripts/core/audio_source.py::load_source_audio`: the whole song, mono 44100 Hz (hardcoded, not `audio.sample_rate`), the same source a render reads. Steps 2 and 3 get the first 120 s (`scripts/core/analysis_pipeline.py::_ANALYSIS_SECONDS`).
2. `scripts/core/genre.py::detect_genre` on the first 60 s. `confidence` is the winner's share of the top two scores, so 0.5 is a tie.
3. `analyze_structure(audio, sr, key_profile, stems_dir=song_dir)`: tracker, bar grid, per bar RMS and centroid, `scripts/core/dj_analysis.py::_label_sections`, `scripts/core/dj_analysis.py::_detect_phrase_boundaries`, `scripts/core/key_detection.py::detect_key`, `scripts/core/key_detection.py::detect_key_segments` mapped onto sections, then `scripts/core/music_intelligence.py::compute_track_vector`, which overwrites the key fields and fills energy, danceability, vocal and chord fields.
4. `scripts/core/dj_analysis.py::find_phrase_boundaries` over the whole song when it is longer than the 120 s.
5. Merge into `meta.json`, then the `analysis.json` write. A write that fails puts the reason in `save_error`, and `task_analyze` raises on it.
6. `scripts/core/music_index.py::MusicIndex.upsert_song`.

`task_analyze` rewrites the `ValueError` a clip with no full bar raises into `no beats detected in '<song>'` when fewer than 4 beats exist.

`scripts/core/analysis_pipeline.py::has_analysis` is the "analysed" predicate everywhere: both files exist and `meta.json` has a non null `bpm`.

### Files

`meta.json` keys written by `run_song_analysis` (merged, `None` dropped): `bpm` (octave corrected, 0.1 rounding), `genre`, `key`, `mode`, `camelot` (sharps only), `energy_mean`, `energy_std`, `danceability`, `beat_strength`, `tempo_stability`, `vocal_density`, `vocal_mean_pitch_hz`, `vocal_voiced_fraction`, `spectral_centroid_hz`, `chroma_vector` (12 floats), `duration`, `drop_position`. Key, mode and camelot are empty strings when no key was found. Not persisted: key confidence, bars, beats, per phrase keys. Other writer: `MusicIndex.upsert_song` through `scripts/core/music_index.py::_quick_features`, which writes raw RMS into `energy_mean` (a different scale); with `persist=False`, as `GET /library/similar/{name}` calls it, it writes nothing. `GET /recommend/{name}` keeps its quick tempo estimates in memory.

`analysis.json` is `{bpm, phrase_boundaries, sections, duration, key, camelot}`, written only by `run_song_analysis`. Readers: the song info builder in `scripts/api/routers/_helpers.py` (duration shown in the UI), and `scripts/api/routers/library.py::export_cues` (8 hot cues spread over the song). Its `phrase_boundaries` and `duration` cover the whole song; its `sections` cover the analysed 120 s. The CLAP index build in `scripts/core/crate_digger.py` takes `energy_mean` from `meta.json`.

### Beat grid and bars

- Tracker: `scripts/core/beat_tracker.py::get_configured_tracker` reads `analysis.beat_backend` (default `auto`; `config.yaml` has no `analysis:` block, so only `config.local.yaml` or `REMIXMATE_ANALYSIS_BEAT_BACKEND` changes it). `auto` picks `scripts/core/beat_tracker.py::BeatThisTracker` when `import beat_this` works, else `scripts/core/beat_tracker.py::LibrosaBeatTracker`. The repo `.venv` has no `beat_this` package, so local runs use librosa.
- `scripts/core/beat_tracker.py::BeatResult`: `beat_times`, `beat_frames` (hop 512), `downbeat_times`, `bpm`, `sr`, `backend`.
- BPM goes through `scripts/core/beat_tracker.py::resolve_bpm_octave` (onset autocorrelation, log normal prior centred at 122 BPM, range 70 to 180). The librosa backend first refines the scalar with `scripts/core/beat_tracker.py::refine_bpm_from_beats` (mean of inlier beat intervals), because librosa's tempo sits on the lag grid. When the octave moves, `scripts/core/beat_tracker.py::beats_at_octave` thins or fills the beats to match, so four beats are always one bar at the reported BPM.
- Downbeats on the librosa path are `beat_frames[::4]` from the first detected beat. No downbeat phase detection happens by default.
- Bar grid in `analyze_structure`: with predicted downbeats (`BeatThisTracker`) a bar runs from one to the next (`scripts/core/dj_analysis.py::_bars_from_downbeats`). On the librosa path bar `i` spans `beat_times[4i]` to `beat_times[4i+4]`, one entry per complete group of four beats. Trailing beats past the last full bar carry a bar index with no `bars` entry. Fewer than four beats means no bars, and `analyze_structure` raises `ValueError` "no beats or bars detected".
- `SongStructure.bar_start_time` falls back to `bar * 4 * 60 / bpm` outside the grid; `SongStructure.phrase_boundary` rounds up to a multiple of 8 counted from the first detected beat, not from a musical phrase start.
- Genre, danceability and the phrase detector fallback each run their own `librosa.beat.beat_track`; the genre BPM feature is not octave corrected.

### Sections and phrases

- `_label_sections`: per bar RMS normalised to the loudest bar, smoothed over 4 bars. Above mean + 0.2 is `drop` (centroid above 0.65) or `chorus`; below mean minus 0.15 is `intro` (first 20 percent), `outro` (last 20 percent) or `break`; a rise above 0.08 is `build`; else `verse`. Early and late quiet bars are forced to intro and outro. A run under `min_section_bars=4` joins its neighbour, so the sections cover every bar.
- `scripts/core/dj_analysis.py::Section` carries type, bar range (end exclusive), times, average energy and centroid, plus per phrase key fields ("" and 0.0 mean not computed). Mixable exits are outro, break, verse; mixable entries are intro, break, verse.
- `_detect_phrase_boundaries`: beat synchronous `chroma_cqt`, cosine self similarity, Foote checkerboard novelty over 8 beats, peaks at least 8 beats apart, then `scripts/core/dj_analysis.py::_snap_to_bar_grid` to a downbeat within two bars, preferring bars at multiples of 8 from the first downbeat. Returns `[]` on error or under 16 beats. Stored as `SongStructure.phrase_boundaries` in seconds.
- Phrase boundaries feed `plan_transition` and, through `analysis.json`, the exported cues. The structure endpoint returns `sections`, `key_segments` and `downbeat_times`, not phrase boundaries.
- Per phrase key: `detect_key_segments` on 30 s windows at 50 percent overlap; each section takes the segment active at its midpoint.

### Key and Camelot

Canonical table: `scripts/core/key_detection.py::CAMELOT` with `scripts/core/key_detection.py::NOTE_NAMES` (sharps; A minor is 8A, C major is 8B). `DEVELOPING.md` "Gotchas" calls it the single source of truth. Other tables that must match it:

| Table | Matches? | Live callers |
|---|---|---|
| `scripts/core/music_intelligence.py::CAMELOT` | identical copy | `scripts/core/music_intelligence.py::detect_key` |
| `scripts/core/track_metadata.py::_CAMELOT` via `scripts/core/track_metadata.py::key_to_camelot` | same codes | external metadata lookups, legacy CLI |
| `scripts/core/spotify.py::spotify_key_to_camelot` | not audited | Spotify track parsing |
| `scripts/core/musical_analysis.py::CAMELOT_WHEEL` | derived from it, number only (the ring letter is dropped) | legacy CLI, `scripts/core/python_bridge.py`, `scripts/core/real_optimizer.py`, `tests/e2e_test_suite.py` |
| `frontend/src/components/camelotKey.ts::parseCamelot` | reads a code, holds no table | Mix Deck, Widget |

Key detectors, all Krumhansl style correlation:

| Detector | Used by | Notes |
|---|---|---|
| `scripts/core/key_detection.py::detect_key` | `analyze_structure`, `detect_key_segments` | HPSS, CQT at 36 bins per octave; profiles `ks`, `edma`, `edmm`, `auto` (centroid picks edmm or edma); an invalid profile raises `ValueError` (the routes refuse it with 422 first); any other failure, and silence, returns empty key names at confidence 0.0 |
| `scripts/core/music_intelligence.py::detect_key` | `compute_track_vector` without a key tuple, `_quick_features` | KS only, no HPSS |
| `scripts/core/track_metadata.py::LocalAnalysisProvider.from_file` | legacy CLI | loudest chroma bin |
| `scripts/core/musical_analysis.py::MusicalAnalyzer._detect_key_chroma`, `scripts/core/metrics.py::AudioMetrics.detect_key` | legacy CLI, e2e suite | whole track chroma, no HPSS |

Confidence is `(best_r + 1) / 2`, and the best of the 24 correlations is never negative, so a successful detection reports at least 0.5. The planner therefore trusts a section key only from 0.80 (`scripts/core/dj_analysis.py::_MIN_SECTION_KEY_CONF`); that number is not tuned on labelled songs.

Harmony scorers disagree on the same pair; pick the one your caller already uses:

| Scorer | Rule | Callers |
|---|---|---|
| `scripts/core/key_detection.py::key_consonance` | 1 minus a fifth per step between the Camelot numbers, 0 from five steps on; a relative pair scores 1; 0.5 for an unknown key | `plan_transition` `harmonic_score`, which drives the clash cut, the auto exit effect and the stem blend gate |
| `scripts/core/music_intelligence.py::_camelot_move_analysis`, `scripts/core/music_intelligence.py::camelot_harmonic_score` | DJ_THEORY move table; a step that also changes ring is `diagonal`, 0.75 | `scripts/core/music_intelligence.py::compute_transition_score` (render `ts_*` fields), classic plan |
| `scripts/core/recommend.py::_camelot_score` | the same function; `None` for an unknown key, and `_composite_score` then marks the match down | `GET /recommend/{name}` |
| `scripts/core/track_metadata.py::MetadataClient.compatibility_score` with `scripts/core/key_detection.py::camelot_distance` | relative pair scores like a wheel neighbour (0.85); distance 6 and up scores 0 and vetoes | `POST /compatibility`, `GET /compatibility/matches/{name}` |
| `scripts/core/key_detection.py::camelot_modulation` | named moves with a cost | `scripts/core/setlist_planner.py::transition_cost`, `GET /setlist/camelot/modulation` |
| `scripts/core/key_detection.py::pitch_shift_for_camelot` | 0 when compatible, else smallest shift up to 3 semitones | `plan_transition` `suggested_pitch_shift` |
| `scripts/core/tiv_scoring.py::tiv_harmonic_score` | TIV distance | `plan_transition` `tiv_compatibility`, from `SongStructure.mean_chroma` |

### Track vector and similarity

- `scripts/core/music_intelligence.py::MusicVector` from `compute_track_vector`: bpm, key fields, energy curve and stats, drop position, spectral features, danceability triple, vocal density and pitch, chord sequence, chroma. Stored on `SongStructure.music_vector`; `task_dj_remix` reuses it for `compute_transition_score`. The vocals stem is resolved through `scripts/core/audio_source.py::stem_files` by folder name under the library dir, not by the passed path.
- `scripts/core/music_index.py::_build_vector` builds the vector for `GET /library/similar/{name}` (weighted cosine, `scripts/core/music_index.py::_DEFAULT_WEIGHTS`). The key takes 12 dimensions, one per note of its scale, so related keys come out close; an index saved before version 3 is converted on load.
- `GET /library/crate-search` and `POST /library/build-clap-index` use `scripts/core/crate_digger.py`; see `DEVELOPING.md` "Embedding index vs. CLAP index".

## Transition planning

`plan_transition` in `scripts/core/dj_analysis.py` decides every field of `TransitionPlan`. Background: `docs/DJ_THEORY.md` sections 4 and 6; `DEVELOPING.md` "Key design decisions".

| Field | Rule | Consumed by |
|---|---|---|
| `transition_bars` | Request value (8 to 64). Without one: 8 when the BPM ratio differs from 1 by more than 0.08, else `dj.default_transition_bars`. Always rounded up to a multiple of 8 (12 becomes 16). Cut to 8 when `harmonic_score` is below 0.35 and bars are 16 or more | all renderers, stepped step count, bass swap |
| `transition_seconds` | `transition_bars * 4 * 60 / bpm_a`, recomputed after the clash cut | window length everywhere |
| `exit_bar_a`, `exit_time_a` | `SongStructure.best_exit_bar` capped at `total_bars - transition_bars`, then overridden by the last phrase boundary before 85 percent of duration, snapped to a phrase | window start in A, spectral sync window |
| `entry_bar_b`, `entry_time_b` | `SongStructure.best_entry_bar`, then the first phrase boundary after 0 s, then spectral matching when on | window start in stretched B |
| `bpm_a`, `bpm_b` | tracker BPM | stretch, bar length, echo spacing |
| `tempo_shift_ratio` | `bpm_a / bpm_b`, a rate: above 1 speeds B up | `_time_stretch`, entry index |
| `harmonic_score` | `key_consonance` on the local section key at the cue when its confidence is at least 0.80, else the whole track key; with `can_shift_key` (both songs have stems, current engine) B counts as already moved by `suggested_pitch_shift` | clash cut, auto exit effect, stem gate |
| `tiv_compatibility` | `scripts/core/tiv_scoring.py::tiv_harmonic_score` on both mean chromas; `None` when either is missing | `scripts/core/remix_recipe.py` only |
| `suggested_pitch_shift` | `pitch_shift_for_camelot` on whole track codes | `render_stem_blend` only |
| `eq` | `scripts/core/dj_analysis.py::EQPlan`, built after the clash cut | renderers |

`EQPlan`: `hp_start_hz` and `hp_end_hz` from `dj.hp_filter_start_hz` and `dj.hp_filter_end_hz` (only the classic engine still ramps a high pass on B; the live renderers read neither); `bass_swap_bar = transition_bars // 2`; `bass_crossover_hz` from `dj.bass_crossover_hz` (A high pass after the swap); `hp_ramp_bars` and the fade bar fields are metadata no renderer reads.

Planning traps:
- On the librosa path bars are `beat index // 4` from the first detected beat, so exits and entries need not start on a real downbeat. On made up songs bar 1 met bar 1 in 43 of 134 pairs without a pickup and 87 of 461 with one (`docs/showcase/evidence/21-pairs.txt`), and no warning covers it. The optional `beat-this` package fixes that: it predicts downbeats.
- The crossover and the key shift limit are module constants in `scripts/core/dj_analysis.py`, read from config at import, so a config change needs a restart.
- `transition_effect`, `bridge_beat_mode` and `bridge_beat_genre` are closed lists in `scripts/api/schemas.py`; an unknown value is a 422.
- The clash cut, the auto exit effect and their 0.35 (`scripts/core/dj_analysis.py::_CLASH_SCORE`) mean four or more steps apart on the wheel.
- The voice values of a song (`vocal_density`, `vocal_mean_pitch_hz`, `vocal_voiced_fraction`) go into scores and suggestions only. Neither `plan_transition` nor `apply_spectral_matching` reads them, so nothing keeps a cue out of a sung line.
- `scripts/core/dj_analysis.py::mix_warnings` names a clash, a tempo change over 8 percent and an unsteady tempo. It never changes the plan. Unsteady means the bars wander over 100 ms from an even grid once single odd bars are left out, because the tracker can slip half a beat in a steady song (MX-69). All limits were set on made up audio (`tests/test_mix_warnings.py`).
- `scripts/core/dj_analysis.py::beat_warnings` says when the beats of two songs may be up to half a beat apart at the cues (MX-69). It never changes the plan either. It compares where the low drum falls in the beat at both cues (`scripts/core/dj_analysis.py::_low_drum`); without a clear low drum in one song, bars of that song that jump by half a beat anywhere are enough to warn. `scripts/api/task_modules/remix.py::_beat_warnings` calls it for every pair of neighbours, and a check that fails gives a warning too. What it catches and how often it warns for nothing, on made up songs: `docs/showcase/evidence/21-pairs.txt`.
- `scripts/core/dj_analysis.py::speed_warnings` names a song whose drums repeat after 2 2/3 of the beats that were heard, which is what a bar comes to when the speed was heard at two thirds of the true one (MX-71). Songs in triplets can set it off although they were heard right: 17 of 40 made up ones (`tests/speed_warning_cost.py`, `docs/showcase/evidence/24-speed-cost.txt`). It never changes the plan. `scripts/api/task_modules/remix.py::_beat_warnings` calls it once for all songs of a mix.

## Rendering

All three renderers live on `scripts/core/dj_engine.py::DJEngine`. `render` and `render_chain` share the transition window, `scripts/core/dj_engine.py::DJEngine._transition_window`; `render_stem_blend` has its own, where `auto` adds no exit effect. The entry index code is in all three.

### render

`DJEngine.render(track_a, track_b, plan, full_output, bridge_beat, bridge_gain, transition_effect)`: full renders and previews without the stem path, and the fallback inside `render_stem_blend` when no stem loads. Window length T is `transition_seconds`.

| Span | Song A | Song B |
|---|---|---|
| before window | untouched | absent |
| 0 to T/2 | full level, exit effect over the whole window | multiplied by zero |
| T/2 (bass swap) | high pass at 150 Hz from here on (`scripts/core/dj_engine.py::_butter_highpass`) | enters with full bass |
| T/2 to T | 3 band fade out (`DJEngine._apply_dynamic_eq_fade`, fixed 150 Hz and 2500 Hz splits) | 3 band fade in; only the mid band is equal power, and every band ends at full level |
| after window | gone | rest of stretched B |

- Exit effect: `auto` and `stepped` resolve to `filter` (`scripts/core/dj_engine.py::_apply_filter_sweep`, low pass sweep) when `harmonic_score` is in [0, 0.35), else `echo` (`scripts/core/dj_engine.py::_apply_echo_out`: four echoes one beat apart at `bpm_a`, each 0.4 times the previous, peak normalised only above 1; a chain uses the chain's tempo). `reverb` is `scripts/core/dj_engine.py::_apply_reverb_tail`. `none` leaves A as it is.
- Bridge beat: tiled, sine arch over the window, times `bridge_gain` (clamped to [0, 1]).
- Input guards raise `ValueError` for `transition_seconds` outside (0, 300], non positive BPM or non finite audio.
- Output is peak normalised to 0.891 (about -1 dBFS).

### render_chain

`DJEngine.render_chain(tracks, plans, bridge_beats, bridge_gain, transition_effect, stems_dirs)`, called by `scripts/api/task_modules/remix.py::task_dj_chain` for 2 to 8 songs.
- Every song after the first is stretched once to song 1's BPM; cue times map through the `_orig_to_stretched` closure inside `render_chain`; window length uses song 1's BPM.
- Per pair: the same grid lock and the same transition window as `render`.
- Segments: pre A, window, each middle song's body up to the next exit, last song's tail. Plan i and plan i+1 are made apart: when the middle song's exit comes before its entry overlap ends, the entry backs up until both overlaps fit and the exit moves on by whole bars, so no stretch plays twice. The task refuses a middle song with fewer bars than its two overlaps (`scripts/api/task_modules/remix.py::_check_length`). Peak normalise to 0.891. The task fades the last 3 s when the last song was cut at the load cap, as in a two song mix.
- The stem branch is dead because the task never passes `stems_dirs` (MX-09). If you wire it, the window would come from `render_stem_blend` on unstretched tracks while the body comes from the chain's stretched audio. Traps for the fix: the classic `scripts/core/classic_engine/dj_engine.py::DJEngine.render_chain` takes no `stems_dirs`, and `tests/test_render_e2e.py::test_chain_stops_between_songs_once_cancelled` runs chains on classic, so pass the argument only when `eng.name == "current"`; the branch gate is `Path(stems_dirs[i]).is_dir()`, and a song dir always exists, so pass `None` for songs that fail the `has_stems` check `task_dj_remix` does, or `render_stem_blend` quietly falls back to `render`; the branch passes no `transition_effect` to `render_stem_blend`, applies no `_should_use_stem_blend` gate, and renders at the plan's own cues even when the chain moved them.

### render_stem_blend

`DJEngine.render_stem_blend(track_a, track_b, plan, stems_dir_a, stems_dir_b, full_output, bridge_beat, bridge_gain, transition_effect)`:

1. `scripts/core/dj_engine.py::_load_stem` for vocals, drums, bass, other (FLAC before WAV, resampled). If either side loads none, return `render(...)`.
2. Stretch B and every B stem by `tempo_shift_ratio`.
3. In the same pass, pitch shift B and its stems by `suggested_pitch_shift` when nonzero and at most 3. This transposes the rest of song B too.
4. Per stem LUFS with `scripts/core/mastering.py::normalize_stems_to_corpus_targets` and `scripts/core/mastering.py::load_stem_targets` (`load_stem_targets` reads `data/stem_lufs_targets.json` merged over `scripts/core/mastering.py::_STEM_FALLBACK_TARGETS`; without the file the fallbacks are per stem, drums -18.5, bass -21.0, vocals -19.5, other -21.5 LUFS). Then `scripts/core/dj_engine.py::_match_stem_level` moves each song's four stems by one gain, so their sum is as loud as the song itself over the two bars at its seam.
5. Entry index, clamp, grid lock, same arithmetic as `render`.
6. Masking EQ on the vocals, drums and other windows: `scripts/core/spectral_mixing.py::unmask_stem_pair` with `protect_bands=[0]`, keys `dj.masking_eq_enabled`, `dj.masking_eq_strength`, `dj.masking_eq_max_atten_db`.
7. `scripts/core/dj_engine.py::_stem_similarity` picks a curve from `scripts/core/dj_engine.py::_stem_crossfade_curves` (MX-58); `stepped` uses `scripts/core/dj_engine.py::_stepped_crossfade_curves` instead.
8. Bass: `scripts/core/dj_engine.py::_stem_bass_ramp` at `bass_swap_bar`, 100 ms taper ending at the swap for A and starting there for B.
9. Bridge beat. A window rendered alone (`full_output=False`) is scaled only if its peak exceeds 1.
10. 30 ms equal gain `scripts/core/dj_engine.py::_seam_blend` at both edges, concatenate, scale only if the full peak exceeds 1.

| Stem similarity | Curve | Equal power |
|---|---|---|
| at least 0.75 | A holds then fades, looped from its last 2 bars (skipped under `stepped`); B linear in | no, sums above unity mid window |
| 0.40 to 0.75 | cos and sin over the whole window | yes |
| below 0.40 | A out over the first half, B in over the second | no, silent midpoint by design |
| `stepped` | square root staircase, one plateau per beat | yes |
| bass stem | swap at `bass_swap_bar` | never doubled, briefly absent |

Exit effect: `echo`, `filter` and `reverb` asked for by name go on A's vocals, drums and other before their fade (`scripts/core/dj_engine.py::_apply_exit_effect`, shared with `render`), never on the bass. Trap: `auto` and `stepped` add none here, unlike in `render`; giving `auto` one would change how every split pair sounds.

### Differences at a glance

| | `render` | `render_chain` | `render_stem_blend` | preview (`full_output=False`) |
|---|---|---|---|---|
| Caller | `task_dj_remix` without stem path | `task_dj_chain` | `task_dj_remix` when the gate passes | `task_remix_preview`, through `render_stem_blend` when the same gate passes, else `render` |
| B audible from | T/2 | T/2 | window start, curve dependent | as the path taken |
| Gain curve | 3 band dynamic fade | as `render` | per stem by similarity | as the path taken |
| Bass | A high pass after swap | A high pass after swap | stem mute and ramp | as the path taken |
| Exit effect | yes | yes | by name only, not under `auto` | as the path taken |
| Pitch shift | no | no | yes | as the path taken |
| Load cap | `remix.max_song_seconds` | same | same for the full mixes; the four stems are loaded whole by `scripts/core/dj_engine.py::_load_stem` and stretched (and pitch shifted) at full length before the window is sliced | same |
| Final level | peak 0.891 | peak 0.891 | scale down to peak 0.891 | peak 0.891 |
| After | spectral sync, master at `audio.target_lufs` | master at -8 LUFS, no sync | spectral sync, master | nothing, PCM_16 |

Preview parity: the preview loads, plans and picks its path as the full render does (`tests/test_render_e2e.py`, `tests/test_mixing_fixes.py`). It skips the seam blend, sync and mastering, and scales the window to peak 0.891. The Mix Deck preview sends the length and the effect; the preview request has no preset.

## Beat alignment and tempo

- `scripts/core/dj_engine.py::_time_stretch` clamps through `scripts/core/dj_engine.py::_safe_ratio` to [`_MIN_STRETCH`, `_MAX_STRETCH`] (0.5 to 2.0; non finite or non positive becomes 1.0), warns near a bound (an octave error signature), and returns the input unchanged when the ratio is within `_NO_STRETCH_BAND` (0.002) of 1 and no pitch shift is asked for. Otherwise `scripts/core/dj_engine.py::_phase_vocoder` runs once for tempo and key together. It locks each bin to its spectral peak; librosa's vocoder does not, loses about 3 dB per pass and smears drum hits (MX-68).
- Entry index: `entry_time_b * sr` divided by `scripts/core/dj_engine.py::_effective_ratio`, the rate that was really applied (1.0 inside the no stretch band), then `scripts/core/dj_engine.py::_clamp_entry_sample` backs the entry up by whole bars until a full window exists. All three renderers share both helpers.
- Grid lock: both cues are tracker bar starts and stretched B runs at A's tempo, so B's window starts exactly on its own bar start and nothing else moves it. Do not bring back a correction that compares the cues modulo a bar from sample 0: each file has its own lead in (`tests/test_beat_alignment.py`). The lock is as good as the tracker, which can slip half a beat inside a song (MX-69): `scripts/core/beat_tracker.py::LibrosaBeatTracker` drops beats in the silence before the music and takes the first one left as beat 1, so a song that opens with a pickup still has its bars, not its beats, out of step.
- `tempo_shift_ratio` is `bpm_a / bpm_b` and only B is stretched. The classic engine had this inverted until e251f22 (see "Engine selection").
- `scripts/core/gpu.py::gpu_time_stretch` is plain `librosa.effects.time_stretch` and is not used by the live renderers. Its GPU branch raised on every GPU and was removed. Used by the classic engine, `scripts/core/instrument_lab.py`, `scripts/core/musical_analysis.py` and `scripts/core/real_optimizer.py`.

## Spectral matching and sync

Design notes: `DEVELOPING.md` "Key design decisions" (Learned spectral cue matching, Dynamic spectral sync). Both are engine agnostic and run from the task module, so they apply to classic renders too.

Matching, `scripts/core/spectral_matching.py::choose_entry_bar` (gated by `dj.spectral_matching`):
- A's profile is the `transition_seconds` before its exit, not the audio that plays in the window.
- Candidates are B's bars 0, 8, 16 and so on up to `scripts/core/spectral_matching.py::_MAX_CANDIDATES`, compared as mel trajectories (`scripts/core/spectral_matching.py::mel_trajectory`, `scripts/core/spectral_matching.py::trajectory_similarity`) in B's original time, weighted by `scripts/core/spectral_matching.py::SpectralMatchModel` weights, times `scripts/core/spectral_matching.py::_drop_alignment_factor`.
- Learning: `record_render` and `scripts/core/spectral_matching.py::apply_feedback` write `data/spectral_match_model.json` and `data/spectral_match_history.json` at `dj.spectral_matching_lr`; `REMIXMATE_SPECTRAL_LEARNING` off freezes it. Any exception leaves the plan untouched.

Sync, `scripts/core/spectral_sync.py::sync_transition_spectrum` via `apply_spectral_sync` (gated by `dj.spectral_sync`):
- Window starts at `exit_time_a` on the rendered timeline for `transition_seconds`. The target morphs by a raised cosine from the 8 s before to the 8 s after, over the part where B is audible: the second half for the plain crossfade, the whole window for the stem blend.
- Gains capped at `dj.spectral_sync_max_db`, damped on high flux frames, smoothed, tapered to 0 dB at both edges, skipped when the window does not fit.
- The bass guard leaves every bin at or below `dj.bass_crossover_hz` alone.
- Not run for chains or previews.

## Mastering

Background: `docs/DJ_THEORY.md` "6. EQ and Frequency Management" (Gain Staging).

| Caller | Function | Target |
|---|---|---|
| `task_dj_remix`, current | `scripts/core/mastering.py::master_mix` | `audio.target_lufs` in `config.yaml`, fallback in `_resolve_engine` |
| `task_dj_remix`, classic | `scripts/core/classic_engine/mastering.py::master_mix` | `scripts/core/classic_engine/__init__.py::CLASSIC_DJ_TARGET_LUFS` |
| `task_dj_chain`, either engine | the engine's `master_mix` | literal -8.0 at the call, ignores config |
| `task_remix_preview` | none | peak 0.891, 16 bit |
| `scripts/core/style_transfer.py::_master_and_save`, `scripts/core/inpainting.py::run_inpainting` | current `master_mix` | literal -14.0 |
| `scripts/core/instrument_lab.py::render_combo` | none | peak 0.891, LUFS measured only |

`config.local.yaml` sets neither `audio.target_lufs` nor `dj.mixing_engine` (as of 72e2368, `grep -c target_lufs config.local.yaml` and `grep -c mixing_engine config.local.yaml` both printed 0), although a comment in `_resolve_engine` suggests -8.0 there for club use.

Current `master_mix` steps:
1. `scripts/core/mastering.py::normalize_to_lufs`: one gain to the target, clamped to plus or minus 20 dB, skipped at or below -70 LUFS.
2. `scripts/core/mastering.py::apply_limiter`: 4x oversampled look ahead peak envelope, 2 ms attack and 50 ms release through `scripts/core/mastering.py::_smooth_gain_envelope` (numba with a Python fallback), clip at the ceiling, decimate, then one corrective gain if the true peak is still over. Ceiling -1 dBFS.
3. Make up: `scripts/core/mastering.py::master_mix` measures loudness after limiting and runs at most 3 make up passes (gain applied before the limiter, 0.3 LU tolerance, 6 dB cap) toward the level step 1 reached. `lufs_gain_applied` holds the normalise gain plus the make up gain. This applies to every caller of `scripts/core/mastering.py::master_mix`, the -8.0 chain included, and not to the classic chain.
4. Report with `scripts/core/mastering.py::compute_lufs` (own BS.1770 gating, not pyloudnorm). `scripts/core/mastering.py::QualityReport` fields: `lufs_integrated`, `lufs_target`, `lufs_gain_applied`, `peak_dbfs`, `has_clipping`, `clip_count`, `dynamic_range_db`, `passed`, `notes`. Clipping is judged on the input to `master_mix` (MX-44). `passed` is false on input clipping, output LUFS more than 3 LU off target, or a peak over the ceiling. The truncation fade runs before mastering, so the report describes the saved file. Mix Deck warns when `quality_passed` is false.

Classic `master_mix`: same normalise step, then a sample peak limiter with one time constant in a per sample Python loop (slow on long mixes) and a hard clip; clipping verdict: MX-21.

Per stem loudness (current engine only): corpus targets come from `POST /library/calibrate-lufs` (`scripts/api/routers/library.py::calibrate_stem_lufs`, operator only) through `scripts/core/mastering.py::analyze_library_stem_targets` and `scripts/core/mastering.py::save_stem_targets`. `scripts/core/mastering.py::normalize_stems_to_target` has no production caller.

## Stems

Procedures: `DEVELOPING.md` "Stem processing (Demucs)" and the `stem-processing` skill.

| Route | Guards | Task |
|---|---|---|
| `POST /stems/split` (`scripts/api/routers/stems.py::stem_split`) | `require_operator`, `scripts/api/routers/stems.py::_stem_split_enabled` (503 unless `REMIXMATE_STEM_SPLIT_ENABLED`), job cap, `_require_song` | `scripts/api/task_modules/stems.py::task_stem_split` |
| `POST /stems/split-batch` (`scripts/api/routers/stems.py::stem_split_batch`) | same | `scripts/api/task_modules/stems.py::task_batch_stem_split` |
| `POST /stems/compress`, `POST /stems/compress-batch` | `require_operator` | `scripts/api/task_modules/stems.py::task_compress_stems`, `scripts/api/task_modules/stems.py::task_batch_compress_stems` |
| `POST /library/initialize` (`scripts/api/routers/library.py::initialize_library`) | operator, split flag | `scripts/api/task_modules/analysis.py::task_initialize_library` (split, compress, index) |

Other callers of `scripts/core/stems.py::separate_song_stems`: operator ingest through `scripts/download.py::_separate_stems` and `remixmate add --split` through `scripts/core/local_ingest.py::add_song` (both always `enhance=False`), and the module CLI. API splits default to `enhance=True`, so API and ingest stems come from different input processing.

`separate_song_stems`:
1. Source from `scripts/core/audio_source.py::resolve_source_file` (`full.wav`, then `full_enhanced.wav`); stems alone cannot be split again.
2. Load mono 44100 Hz. `preview_seconds` requires an explicit `output_dir` so a preview never lands in the library.
3. Enhance when asked: `scripts/core/audio_enhance.py::enhance_audio` (filters, gate, compression, LUFS -14, then `scripts/core/audio_enhance.py::apply_true_peak_limiter`, the mastering limiter), written to `full_enhanced.wav`.
4. Demucs as a subprocess, model from `scripts/api/schemas.py::StemSplitRequest` (one of `htdemucs`, `htdemucs_ft`, `mdx_extra`; null means `separation.model`); a GPU failure retries once on CPU.
5. Fail when any of the four stems is missing, before a file is moved. Else move the four WAVs into the song dir, delete a `.flac` of the same stem, and rewrite each as mono 24 bit at the level Demucs gave it, so the four still add up to the song.

Interpreter (`scripts/core/stems.py::_venv_python`): the first existing of the shebang interpreter of a `demucs` script on `PATH`, `remix-env/bin/python3`, `remix-env/bin/python`, then `sys.executable`. On this checkout `remix-env/` exists (gitignored) with its own demucs and torch, so Demucs normally runs there, not in `.venv`. Deleting `remix-env/` moves Demucs to `sys.executable`. Device: `separation.device` in `config.yaml`; its default `auto` means `scripts/core/stems.py::_detect_device` through `get_device`.

Pruning, `scripts/api/task_modules/stems.py::_prune_after_split` after every successful split: gated by `library.prune_on_download` (fails closed), then `scripts/core/library.py::LibraryManager.prune_raw` and `scripts/core/library.py::LibraryManager.prune_enhanced`, which delete `full.wav` and `full_enhanced.wav` only when all four stems pass `scripts/core/library.py::_stem_is_healthy` and `library.keep_raw_after_separation` is false. `config.yaml` sets `prune_on_download: true` and `keep_raw_after_separation: false`, so a clean split leaves stems only. Consequences: no resplit with another model, batch discovery skips the song, and the render source becomes the stem sum. Stems split before 2026-12-26 were stored at one loudness per stem, so the sum of those has another balance than the original; only a new split from the original file changes that.

Compression rewrites each WAV as 24 bit FLAC and unlinks the WAV by default; a stem whose FLAC exists is skipped, and a new split removes the old FLAC. `stem_files`, both engines' `_load_stem` prefer `.flac`. The remix gate treats a song as having stems when any one stem file exists. WAV only readers: `scripts/core/paths.py::vocals_path`, `scripts/core/paths.py::other_path`.

## Generative and instrument lab

| Feature | Route | Gate | Task | Core |
|---|---|---|---|---|
| Style transfer | `POST /ai/style-transfer` | `scripts/api/routers/generative.py::_generative_enabled` (503 unless `REMIXMATE_GENERATIVE_ENABLED`) | `scripts/api/task_modules/generative.py::task_style_transfer` | `scripts/core/style_transfer.py::run_style_transfer`, MusicGen melody (`generative.musicgen_model`) via `scripts/core/model_manager.py::get_manager` |
| Inpainting | `POST /ai/inpaint` | same | `scripts/api/task_modules/generative.py::task_inpaint_transition` | `run_inpainting`, DAC and VampNet with `scripts/core/inpainting.py::_inpaint_cosine_fallback` |
| Tokenize | `POST /ai/tokenize` | same, no operator check (MX-50) | `scripts/api/task_modules/generative.py::task_tokenize_stems` | `tokenize_stems`, EnCodec or DAC loaded directly |
| Model status | `GET /ai/models` | same | none | `ModelManager.status` |
| Instrument Lab | `POST /instrument-lab` in `scripts/api/routers/remix.py` | signed in user only; mode `all` is capped at one hour of audio per request | `scripts/api/task_modules/lab.py::task_instrument_lab` | `scripts/core/instrument_lab.py::render_all_combos` |

- The `/ai/*` stack is off unless the flag is set; its packages sit in the `generative` extra of `pyproject.toml`, and VampNet is not on PyPI (see `requirements.txt`). The AI Lab page hides itself when the flag is off.
- Generative output: the core writes into shared staging dirs under the outputs root, then `scripts/api/task_modules/generative.py::_publish_output` moves the file to `gen_<job_id>/` in the caller's outputs dir. `tokenize_stems` writes `tokens/` into the shared library song dir.
- Instrument Lab `render_combo`: anchor tempo from the drums source song (`scripts/core/recommend.py::get_or_estimate_bpm`; a song without one fails the combo), stems via `scripts/core/dj_engine.py::_load_stem`, stretch with `gpu_time_stretch` when BPMs differ by more than 1, sum, trim, peak normalise, write 16 bit WAV under `lab_<id>/`. Mode `targeted` renders single stem swaps; `all` renders every combination. In a label, A is the first song of the request, B the second.

## Engine selection and the classic engine

`_resolve_engine` runs once per job in `task_dj_remix`, `task_dj_chain` and `task_remix_preview` and returns `scripts/api/task_modules/remix.py::MixEngine` (`analyze`, `plan_transition`, `DJEngine`, `master_mix`, `dj_target_lufs`, `name`). It reads `dj.mixing_engine`; any exception, missing key or unknown value yields `classic`. `scripts/core/config.py::DJConfig` defaults to `"classic"`; `config.yaml` sets `current`; `REMIXMATE_DJ_MIXING_ENGINE` overrides both. The engine name lands in each job result as `engine`. Analysis endpoints, setlist planning, `scripts/core/remix_recipe.py` and the CLI bridge always use the current modules.

| Aspect | classic | current |
|---|---|---|
| Beat tracking | `librosa.beat.beat_track` | `get_configured_tracker` |
| Harmonic score | `camelot_harmonic_score` on whole song codes | `key_consonance` on the local section key |
| Bass swap vs clash cut | swap computed before the cut (MX-11) | after the cut |
| Stretch clamp | none | `_safe_ratio` |
| Medium stem curve | raised cosine, equal gain | cos and sin, equal power |
| Stem LUFS, masking EQ, bass ramp, pitch shift, stepped, seam blend, entry clamp | absent | present |
| Limiter | sample peak, Python loop | 4x true peak |
| Remix loudness | -8 LUFS | `audio.target_lufs` |

The frozen rule: `scripts/core/classic_engine/__init__.py` says the package is a byte faithful copy; it is not, as `DEVELOPING.md` says. `git log --oneline -- scripts/core/classic_engine` shows later commits after the vendoring commit f240073: 9e93c05 (a docstring), 530ba73 and e7a053b (lint), and e251f22 (tempo ratio flipped to `bpm_a / bpm_b` and the `render_chain` pre stretch flipped). Classic output no longer matches the reference renders; only the package docstring still says it does (DOC-06). It also calls `scripts/core/music_intelligence.py::camelot_harmonic_score` in the live code, which now scores the diagonal move 0.75. Classic imports from live code only `scripts/core/config.py`, `scripts/core/gpu.py` and `scripts/core/music_intelligence.py`.

Rule: do not edit `scripts/core/classic_engine/` unless the task is explicitly about classic. Shared behaviour goes in `scripts/api/task_modules/remix.py` (as spectral matching and sync do) or in the current modules.

## Legacy and sandbox code

Never edit these unless asked.

| Code | Who reaches it | Edit? |
|---|---|---|
| `scripts/core/python_bridge.py::PythonBridge` | CLI `remixmate bridge` (`scripts/remixmate_cli.py::cmd_bridge`) and its own `main`; `tests/test_bridge_report.py` covers the report and the saved file (the `tests/test_core_modules.py` docstring names a bridge compatibility test that does not exist) | only for CLI bugs |
| `scripts/core/python_mixer.py::PythonMixer` | only `python_bridge.py` | no |
| `scripts/core/pro_audio_chain.py::ProfessionalAudioChain` | only `tests/e2e_test_suite.py`, which CI ignores | no |
| `scripts/core/musical_analysis.py`, `scripts/core/metrics.py`, `scripts/core/real_optimizer.py` | legacy CLI, bridge, e2e suite | no |
| `scripts/core/remix_recipe.py::generate_remix_recipe` | only `tests/test_remix_recipe.py`, no route | safe to extend; reads the current `TransitionPlan` |
| `scripts/remixmate_cli.py::generate_stems_and_params` | no caller | no |
| `scripts/core/classic_engine/dj_engine.py::DJEngine.render_from_stems` | no caller | no |
| `ai_remixmate_feature_lab/` | nothing in `scripts/`, `tests/` or `frontend/src` imports it; excluded from ruff and pytest | read only reference |
| `archive/` | nothing in `scripts/`, `tests/` or `frontend/src` imports it | read only history |

## Set planning and recommendation

Music rules: `docs/DJ_THEORY.md` sections 2, 3 and 9.

| Route | Handler | Core |
|---|---|---|
| `POST /setlist/optimize` | `scripts/api/routers/setlist.py::optimize_setlist` (at most 500 tracks, else 422; the CSV import too) | `scripts/core/setlist_planner.py::SetlistPlanner.optimize` |
| `POST /setlist/import-csv` | `scripts/api/routers/setlist.py::import_exportify_csv` | `scripts/core/setlist_planner.py::parse_exportify_csv`, then `optimize` |
| `GET /setlist/camelot/modulation` | `scripts/api/routers/setlist.py::camelot_modulation` | `scripts/core/key_detection.py::camelot_modulation` |
| `POST /setlist/wordplay` | `scripts/api/routers/setlist.py::find_wordplay` | `scripts/core/wordplay.py::find_wordplay_pairs` |
| `GET /recommend/{name}` | `scripts/api/routers/analysis.py::recommend_songs` | `scripts/core/recommend.py::get_recommendations` |
| `GET /compatibility/matches/{name}` | `scripts/api/routers/analysis.py::compatibility_matches` | `scripts/core/recommend.py::top_compatibility_matches` (409 without cached analysis) |

- `transition_cost` is `w_harmonic * harmonic + w_bpm * bpm + w_energy * energy`, lower is better. Harmonic from `camelot_modulation` (0.5 when a key is missing); BPM cost `|delta| / 30` capped at 1; energy mixes distance from the arc target (`scripts/core/setlist_planner.py::_arc_target_energy`) and the jump from the previous track.
- `optimize` is greedy from an arc dependent anchor. Both routes construct `SetlistPlanner()` bare, so its Markov term never runs. The wordplay bonus lowers the cost of its own pair of songs (`pair_bonus`). `start_track` is not exposed over HTTP. The frontend caller `frontend/src/lib/api.ts::setlistApi` reads only `setlist[].name`.
- `get_recommendations` takes the source BPM from `meta.json` or a 10 s estimate it keeps in memory, estimates a bounded number of uncached songs per call, and ranks with `scripts/core/recommend.py::_composite_score`, where a missing key or energy counts against a song.

## Config keys

All in `config.yaml` unless noted; dataclasses in `scripts/core/config.py`. `DEVELOPING.md` "Gotchas" covers adding a key (it needs a dataclass field).

| Key | File | Reader | Effect |
|---|---|---|---|
| `dj.mixing_engine` | `config.yaml`, env `REMIXMATE_DJ_MIXING_ENGINE` | `_resolve_engine` | `current` or `classic`; anything else is classic |
| `audio.target_lufs` | `config.yaml` | `_resolve_engine` | full remix loudness on current; not chains, previews or generative |
| `dj.default_transition_bars` | `config.yaml` | `scripts/core/dj_analysis.py` at import, only when `plan_transition` receives `transition_bars=None`, which is what a request without `transition_bars` sends | length of the overlap when the client does not choose one (the web UI always sends its own value, 16 to start with). `tests/test_core_modules.py::TestConfig.test_dj_values` pins the key to 8, 16 or 32 |
| `dj.hp_filter_start_hz`, `dj.hp_filter_end_hz` | `config.yaml` | `scripts/core/dj_analysis.py` at import | high pass ramp on B, classic engine only |
| `dj.bass_crossover_hz` | `config.yaml` | `scripts/core/dj_analysis.py`, `scripts/core/spectral_sync.py` | A high pass after the swap; sync bass guard |
| `dj.transition_confidence_threshold` | `config.yaml` | `task_dj_remix` stem gate | stem path cutoff |
| `dj.spectral_matching`, `dj.spectral_matching_lr` | `config.yaml` | `scripts/core/spectral_matching.py` | entry bar choice, learning rate |
| `dj.spectral_sync`, `dj.spectral_sync_max_db` | `config.yaml` | `scripts/core/spectral_sync.py` | post render EQ on or off, gain cap |
| `dj.masking_eq_enabled`, `dj.masking_eq_strength`, `dj.masking_eq_max_atten_db` | `config.yaml` | `scripts/core/dj_engine.py` at import (restart to change), passed to `unmask_stem_pair` from `render_stem_blend` | stem window masking EQ; `strength` 0.0 is full 1x ducking, not off (the multiplier is `2**strength`), only `masking_eq_enabled: false` disables it |
| `remix.max_song_seconds` | `config.yaml` | `_max_song_seconds` | render load cap; the cache window is a separate hardcoded 120 s |
| `remix.max_pitch_shift_semitones` | `config.yaml` | `scripts/core/dj_analysis.py` at import | largest key shift `pitch_shift_for_camelot` may suggest for B |
| `analysis.beat_backend` | `scripts/core/config.py::AnalysisConfig` default, env `REMIXMATE_ANALYSIS_BEAT_BACKEND` | `get_configured_tracker` | `auto`, `librosa`, `beat_this`; else raises |
| `library.prune_on_download`, `library.keep_raw_after_separation` | `config.yaml` | `_prune_after_split`, `LibraryManager.prune_raw` | delete sources after a clean split |
| `separation.model`, `separation.device` | `config.yaml` | `scripts/core/stems.py::separate_song_stems` | when the request names no model or device |
| `separation.preview_seconds` | `config.yaml` | nothing | none; callers pass `preview_seconds` themselves |
| `retention.*` | `config.yaml`, `scripts/core/config.py::RetentionConfig` | `scripts/core/mix_retention.py` | mix age, count, sweep timing |
| `generative.musicgen_model` | `config.yaml` | model manager | style transfer model |
| `metadata.*` | `config.yaml` | `scripts/core/track_metadata.py::MetadataClient` | external lookup for `/compatibility` songs outside the library |
| `library.library_dir` | `config.yaml` | `scripts/core/paths.py` | where `meta.json` and `analysis.json` land |

Env flags read per request: `REMIXMATE_STEM_SPLIT_ENABLED`, `REMIXMATE_GENERATIVE_ENABLED`. Also: `REMIXMATE_SPECTRAL_LEARNING`, `REMIXMATE_DEVICE`. Not read by analysis: `audio.sample_rate`.

## Judging a mixing change

CI (`.github/workflows/ci.yml`) runs pytest twice: once with `-m "not dj_analysis"` ignoring `tests/e2e_test_suite.py`, once with `-m dj_analysis`. Most analysis tests carry the `dj_analysis` marker and skip when librosa or numba fails to import. Commands to run them locally: `DEVELOPING.md` "Commands".

| Change | Run |
|---|---|
| `scripts/api/task_modules/remix.py` orchestration or result fields | `tests/test_render_e2e.py`, `tests/test_mix_credits.py`, `tests/test_spectral_sync.py`, `tests/test_job_meta_request.py`, `tests/test_lifespan.py` |
| Render paths in `scripts/core/dj_engine.py` | `tests/test_behavioral.py`, `tests/test_dj_engine_guards.py`, `tests/test_stem_bass_ramp.py`, `tests/test_stepped_crossfade.py`, `tests/test_mixing_fixes.py`, `tests/adversarial/test_audio_engine_correctness.py`, then `tests/test_render_e2e.py` |
| Analysis or planning | `tests/test_mixing_fixes.py`, `tests/test_core_modules.py`, `tests/test_beat_tracker.py`, `tests/test_behavioral.py`, `tests/test_spectral_matching.py`, `tests/test_render_e2e.py` |
| Cached analysis files | `tests/test_audio_sources.py`, `tests/test_silent_failures.py`, `tests/test_structure_endpoint.py` |
| Harmony scoring | `tests/test_compatibility_score.py`, `tests/test_compatibility_matches.py`, `tests/test_key_shift_rules.py`, `tests/test_tiv_scoring.py` |
| Classic engine | `tests/test_classic_engine.py`, `tests/test_render_e2e.py` |
| Mastering or LUFS | `tests/test_mastering.py` |
| Stems | `tests/test_stems.py`, `tests/test_stems_lab_fixes.py`, `tests/test_prune_after_split_wiring.py`, `tests/test_batch_skip_existing.py`, `tests/test_stem_split_batch_discovery.py`, `tests/test_initialize_library_accounting.py` |
| Generative and lab | `tests/test_stems_lab_fixes.py`, `tests/test_generative_gate.py`, `tests/test_generative_urls.py`, `tests/test_hardening.py` |
| Job store, SSE, cancel | `tests/test_behavioral.py`, `tests/test_job_list_filters.py`, `tests/test_tenancy_jobs.py`, `tests/test_hardening.py`, `tests/test_account_lifecycle.py`, `tests/test_admin_takedown.py` |
| Retention | `tests/test_mix_retention.py`, `tests/test_lifespan.py` |
| Storage prune | `tests/test_storage_prune_safety.py`: its fixture builds `LibraryManager(library_dir=tmp)`, registers songs and patches `scripts.core.library.get_library_manager`, then calls the route function directly; reuse it rather than touching `library/` |
| Setlist | `tests/test_setlist_planner.py`, `tests/test_hardening.py`, `tests/test_silent_failures.py` |

LUFS targets: full remix on current masters to `audio.target_lufs`; on classic to `CLASSIC_DJ_TARGET_LUFS`; chains to a literal -8.0 on both engines; previews are not mastered. The verdict lands in `quality_passed` and `quality_notes`.

Audio on this machine (local only, never in CI):
- `library/` holds 588 entries (as of 72e2368, `ls library | wc -l`).
- 5 of them keep a `full.wav` (as of 72e2368, `ls library/*/full.wav 2>/dev/null | wc -l`) and 5 a `full_enhanced.wav` (as of 72e2368, `ls library/*/full_enhanced.wav 2>/dev/null | wc -l`).
- 588 vocals stem files (as of 72e2368, `ls library/*/vocals.* 2>/dev/null | wc -l`) and 583 `analysis.json` files (as of 72e2368, `ls library/*/analysis.json 2>/dev/null | wc -l`).
- `catalog/` holds 3 song dirs (as of 72e2368, `ls catalog | wc -l`); each holds four stem WAVs, `analysis.json`, `meta.json` and `license.json`, no `full.wav` (as of 72e2368, `ls catalog/*/`).

So nearly every local render loads through the stem sum branch of `load_source_audio`, not an original mix. `tests/test_render_e2e.py` builds its own synthetic library and depends on none of this. Never run a destructive route against `library/` to test a gate.

## How to change a transition safely

1. Pick the renderer. `render` and `render_chain` share `DJEngine._transition_window`; `render_stem_blend` has its own window; the preview uses either. Check whether classic needs the change at all (usually not).
2. Keep these invariants:
   - medium and stepped stem curves satisfy `fade_out**2 + fade_in**2 == 1`; seams stay equal gain;
   - bass is never present from both songs at once (`_stem_bass_ramp` on the stem path, A high pass from `bass_swap_bar` elsewhere);
   - `bass_swap_bar` is computed after the clash cut;
   - `tempo_shift_ratio` stays `bpm_a / bpm_b`, and B is stretched, never A;
   - peak normalisation runs after the bridge beat layer; loudness is set only in `master_mix`;
   - `scripts/core/spectral_matching.py` and `scripts/core/spectral_sync.py` touch only `plan.entry_bar_b`, `plan.entry_time_b` and the rendered array.
3. Keep the result fields listed under "Job lifecycle" stable; the frontend reads them.
4. Run the render row of the table above, then `tests/test_render_e2e.py` (both engines). Several files carry the `dj_analysis` marker, which CI runs as its own step.
5. For timing changes, add a test that plants a click track with a known downbeat offset in each song and asserts the offsets line up in the output, as `tests/test_beat_alignment.py` does for all three renderers.
6. Listen on a real song only after the tests pass, and remember most local songs are stem sums.

## Tests and gaps

Covered: ratio and BPM guards (`tests/test_dj_engine_guards.py::TestSafeRatio`, `tests/test_dj_engine_guards.py::TestTimeStretch`); entry clamps (`tests/test_dj_engine_guards.py::TestRenderIndexClamp`); B silent in the first half (`tests/test_behavioral.py::TestRenderBSilence`); equal power on the medium and stepped curves (`tests/test_behavioral.py::TestEqualPowerCrossfade`, `tests/test_stepped_crossfade.py::TestSteppedCurve`); bass swap after the clash cut (`tests/test_behavioral.py::TestClashPathBassSwap`); seams and masking (`tests/test_behavioral.py::TestSeamBlend`, `tests/test_behavioral.py::TestMaskingAwareMultibandEQ`); stem LUFS (`tests/test_core_modules.py::TestStemLufsNormalization`); planner rounding and ratio direction (`tests/test_core_modules.py::TestDJTransitionPlanner`); structure, per phrase keys, profiles and key fit (`tests/test_core_modules.py::TestDJStructureAnalysis`, `tests/test_core_modules.py::TestPerPhraseKeyDetection`, `tests/test_core_modules.py::TestKeyDetectionProfiles`, `tests/test_core_modules.py::TestKeyConsonance`); job lifecycle, filters, ownership and SSE scoping; retention; remix and chain end to end on synthetic audio with chain cancel, load cap and fade; clash cut, cancel between steps, window seams, sync bass guard, cached analysis, ranking and similarity (`tests/test_mixing_fixes.py`); stem levels, pruned songs, Instrument Lab, setlist (`tests/test_stems_lab_fixes.py`).

Gaps (from the sections' greps over `tests/`):
- Render: no chain with stems.
- Analysis: nothing tests `compute_transition_score`, or `compatibility_score` beyond the relative pair and one far ring change. No test uses a real recording, so no number here is a hit rate on music.
- Stems and lab: no real Demucs run, no `_venv_python` order test, no classic clipping verdict test, no full Instrument Lab session.

## Where docs/DJ_THEORY.md and the code differ

`docs/DJ_THEORY.md` describes DJ practice and the literature. Where the engine does something else, a line that starts with "In this code" says so in that file. Two differences are open work, not wording: the default tracker takes the first beat as a downbeat unless the `beat-this` package is installed, and the planner has one overlap length per mix, not one per genre.
