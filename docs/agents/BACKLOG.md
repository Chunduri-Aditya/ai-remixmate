# BACKLOG

_Ranked problems found while mapping the repo at `72e2368`, for the fix passes that follow. Generated from the mapping run, then edited by hand; edit it by hand from now on._

- Ids are stable and never reused. The commit that fixes an item deletes it here and removes its id from the maps in the same commit.
- Line numbers and quoted lines are as of `72e2368`. Reopen the file before trusting a line.
- Evidence: "confirmed by reading" means the code alone proves the impact; "unproven" means a repro is owed before the fix, and the fix starts with a failing test either way.
- Rank: severity (high: wrong output, data loss, security or a broken flow; medium: degraded or misleading; low: dead code, drift, cosmetic), then confirmed before unproven.

## Index

| id | severity | evidence | title |
|---|---|---|---|
| MX-09 | medium | confirmed | Chain task never passes stems_dirs, so chains never use the stem blend |
| MX-11 | medium | confirmed | Classic plan puts the bass swap at the end of a clash shortened transition |
| MX-69 | medium | confirmed | The beat tracker can slip half a beat inside a song |
| MX-71 | medium | confirmed | The beat tracker can hear fast music at two thirds of its speed |
| MX-21 | medium | unproven | Classic master_mix flags limited samples as clipping |
| OPS-07 | medium | unproven | `docker-compose` and the systemd unit mount the catalog read only while routes write into it |
| DOC-01 | medium | unproven | POST /analyze is not operator gated despite SECURITY.md |
| MX-44 | low | confirmed | Current master_mix clipping check is dead for chain renders |
| DOC-06 | low | confirmed | The classic engine's docstring calls it byte faithful |
| MX-50 | low | unproven | /ai/tokenize writes into the shared library without an operator check |
| MX-58 | low | unproven | Stem similarity compares processed A stems with raw unstretched B stems |
| MX-68 | low | confirmed | gpu_time_stretch loses about 3 dB per pass in the lab and the classic engine |
| MX-70 | low | confirmed | The bridge report's dynamic range divides by the average sample |
| OPS-16 | low | unproven | pages.yml is still dispatchable but its origin is blocked by CORS |

## UI

## Mixing

### MX-09 Chain task never passes stems_dirs, so chains never use the stem blend

- Severity: medium. Evidence: confirmed by reading.
- Where: `scripts/api/task_modules/remix.py::task_dj_chain` (line 618): `mix = engine.render_chain(`
- Symptom: task_dj_chain calls render_chain without stems_dirs, making the documented Gap 1C stem branch unreachable
- Also: Every /dj-chain transition uses the plain render_chain crossfade even when all songs have stems.
- Impact: Chains always use the plain cos/sin crossfade with no stem bass swap, per stem LUFS or pitch shift, even when every song has stems. If wired as is, the stem window (pitch shifted, own grid lock) would not match the unshifted chain body segments.
- Fix sketch: Decide whether chains should use stems; if yes pass song_dir per song and make the stem window reuse the chain's b_start and apply pitch shift to the body too; if no, delete the branch and the docstring claim.

### MX-11 Classic plan puts the bass swap at the end of a clash shortened transition

- Severity: medium. Evidence: confirmed by reading.
- Where: `scripts/core/classic_engine/dj_analysis.py::plan_transition` (line 525): `bass_swap_bar = transition_bars // 2`
- Symptom: When classic is selected and harmonic_score < 0.35 shortens a 16 bar transition to 8, EQPlan.bass_swap_bar stays at 8 (computed from 16 bars), so the swap happens at the last bar instead of the midpoint; the current planner builds the EQ plan after shortening.
- Impact: Wrong bass handover timing on classic renders of clashing pairs; reachable only with dj.mixing_engine: classic (config.yaml sets current, but a missing key or bad value falls back to classic).
- Fix sketch: Leave classic frozen unless classic is the task; if fixed, compute EQPlan after the harmonic shortening block as scripts/core/dj_analysis.py::plan_transition does.

### MX-69 The beat tracker can slip half a beat inside a song

- Severity: medium. Evidence: confirmed by running it on made up songs only.
- Where: `scripts/core/beat_tracker.py::LibrosaBeatTracker`
- Symptom: In the demo's Sample A the bars from the 18th to the 38th sit about 230 ms (half a beat) early; the bars before and after are right to within about 25 ms. In Sample B it starts at the 20th bar and does not come back; the last seven bars are almost a whole beat early. It needs the off beat bass and the melody together (the melody enters at the 17th bar): with either one left out, no bar is off by more than 100 ms.
- Impact: A cue in such a stretch puts song B half a beat off song A. The demo leaves song A and enters song B outside them, so its checks pass. Nothing warns: `scripts/core/dj_analysis.py::mix_warnings` leaves these jumps out, or it would call both steady songs unsteady.
- Fix sketch: Keep the phase of the first bars unless the evidence for a change is strong (compare low band onsets on both phases), then check the bars of made up songs with an off beat bass under a melody against the truth. It changes the bars of real songs too, so listen to some before it lands. The optional `beat-this` package may not have the problem; it was not tried.
- Update 2026-12-30: still open, but no longer silent. `scripts/core/dj_analysis.py::beat_warnings` warns when the beats may be apart at the two cues, for a two song mix and a chain, so "Nothing warns" above no longer holds. The bars themselves are as wrong as before.

### MX-71 The beat tracker can hear fast music at two thirds of its speed

- Severity: medium. Evidence: confirmed by running it on made up songs only.
- Where: `scripts/core/beat_tracker.py::LibrosaBeatTracker`
- Symptom: Made up drum and bass songs of 168 to 177 beats per minute are often heard as 112 to 118. Others of the same speed are heard right.
- Impact: The mix stretches such a song to the wrong speed, so its beat fits the other song's nowhere. `scripts/core/dj_analysis.py::speed_warnings` says so for a two song mix and a chain, and corrects nothing.
- Fix sketch: Where `speed_warnings` fires, track the beats again with a starting speed of 1.5 times the first answer. That check also fires for songs in triplets that were heard right (17 of 40 made up ones, `docs/showcase/evidence/24-speed-cost.txt`), so it cannot trigger a correction as it is.

### MX-21 Classic master_mix flags limited samples as clipping

- Severity: medium. Evidence: unproven.
- Where: `scripts/core/classic_engine/mastering.py::master_mix` (line 292): `clipping, count, peak  = detect_clipping(mastered, threshold_db=ceiling_db)`
- Symptom: Classic checks clipping on the limited output with >= ceiling; its limiter hard clips to exactly the ceiling after a lagging one time constant gain, so pinned samples count and QualityReport.passed goes false.
- Impact: Classic renders the limiter touched (likely most at -8 LUFS) report has_clipping true and quality_passed false, a misleading quality verdict.
- Fix sketch: Judge clipping on the pre limiter input as current mastering.py::master_mix does, or use a threshold just above the ceiling; classic is frozen so only if classic work is in scope.

### MX-44 Current master_mix clipping check is dead for chain renders

- Severity: low. Evidence: confirmed by reading.
- Where: `scripts/core/mastering.py::master_mix` (line 505): `clipping, count, _     = detect_clipping(audio)`
- Symptom: Clipping is judged on the input to master_mix; render_chain peak normalizes its output to 0.891 before mastering, below the -0.3 dBFS threshold, so has_clipping can never be true for chains.
- Impact: QualityReport.has_clipping carries no information for chain mixes (and for render() output unless spectral sync boosted peaks).
- Fix sketch: Decide what the flag should mean (source clipping before engine normalization, or output overshoot) and measure at that point.

### MX-50 /ai/tokenize writes into the shared library without an operator check

- Severity: low. Evidence: unproven.
- Where: `scripts/api/routers/generative.py::tokenize_stems` (line 146): `def tokenize_stems(req: TokenizeRequest, background_tasks: BackgroundTasks = None):`
- Symptom: The generative router only has the env flag gate; tokenize_stems writes library/<song>/tokens/<stem>.npz, while every other library writing route uses require_operator.
- Impact: With the generative flag on in hosted mode, any signed in user writes files into the shared catalog.
- Fix sketch: Add Depends(require_operator) to /ai/tokenize or write tokens under user_outputs_dir.

### MX-58 Stem similarity compares processed A stems with raw unstretched B stems

- Severity: low. Evidence: unproven.
- Where: `scripts/core/dj_engine.py::DJEngine.render_stem_blend` (line 1612): `similarities[s] = _stem_similarity(stems_a.get(s), stems_b.get(s), sr)`
- Symptom: similarities uses stems_b (original B) instead of stretched_b, while stems_a was already LUFS normalised and masking EQ processed; the rms feature is level dependent
- Impact: Curve choice (extended, equal power, sharp) can be driven by level and tempo differences instead of timbre.
- Fix sketch: Compute similarity on matching processed windows (A exit window vs stretched, normalised B entry window).

### MX-68 gpu_time_stretch loses about 3 dB per pass in the lab and the classic engine

- Severity: low. Evidence: confirmed by running it (a 126 BPM song at rate 0.952 went from -17.2 to -20.3 LUFS).
- Where: `scripts/core/gpu.py::gpu_time_stretch` and `scripts/core/key_detection.py::pitch_shift_audio`
- Symptom: librosa's phase vocoder has no phase locking, so a stretched or shifted song comes back quieter and its drum hits wander by up to 40 ms
- Impact: Instrument Lab, the musical analysis helpers and classic engine renders. The live renderers use `scripts/core/dj_engine.py::_phase_vocoder` and are not affected.
- Fix sketch: Move the locked vocoder to gpu.py and call it from both functions, after listening to a real song on the live path.

### MX-70 The bridge report's dynamic range divides by the average sample

- Severity: low. Evidence: confirmed by running it.
- Where: `scripts/core/metrics.py::AudioMetrics.calculate_loudness_metrics`
- Symptom: `dynamic_range_db` is the peak over the plain average of the samples, which is near zero for any music. A mix that averages above zero gets a number such as 82 dB, one that averages below zero gets none.
- Impact: One line in the report of `remixmate bridge`. No renderer reads it.
- Fix sketch: Divide the absolute peak by the RMS computed a few lines above it.

## Operations and security

### OPS-07 `docker-compose` and the systemd unit mount the catalog read only while routes write into it

- Severity: medium. Evidence: unproven.
- Where: `docker-compose.yml::services.api.volumes` (line 23): `- ./library:/app/library:ro`
- Symptom: Compose mounts ./library read only, and remixmate.service's ReadWritePaths omits /mnt/catalog. /analyze, stem split and LibraryManager index saves write meta.json, analysis.json, stems and .index.json into LIBRARY_DIR.
- Impact: Analysis and index writes fail, possibly silently where callers swallow exceptions, so recommendations and similarity may run on stale or missing metadata in deployed setups.
- Fix sketch: Move per song derived data (meta.json, analysis.json, .index.json) under DATA_DIR, or document and allow a writable catalog path; add a readiness check that probes writability.

### OPS-16 pages.yml is still dispatchable but its origin is blocked by CORS

- Severity: low. Evidence: unproven.
- Where: `.github/workflows/pages.yml::on.workflow_dispatch` (line 25): `workflow_dispatch:`
- Symptom: The workflow builds a GitHub Pages frontend that talks to a local API, but cors.py's _LEGACY_BLOCK strips chunduri-aditya.github.io from the allowed origins.
- Impact: A manual dispatch deploys a frontend that cannot call the API; the path is dead.
- Fix sketch: Delete pages.yml or move it to archive/.

## Docs and comments

### DOC-01 POST /analyze is not operator gated despite SECURITY.md

- Severity: medium. Evidence: unproven.
- Where: `scripts/api/routers/analysis.py::analyze_song` (line 327): `@router.post("/analyze", response_model=JobResponse, status_code=202, tags=["analysis"])`
- Symptom: The Operator row in SECURITY.md lists analysis jobs over the shared library as require_operator, but analyze_song (and generative tokenize_stems) have no require_operator dependency. Both write into the shared song folder (meta.json, tokens/).
- Also: Any signed in user can re key a catalog song for everyone (for example key_profile=ks) while /library/analyze-missing requires an operator
- Also: analyze_song is only user gated, but task_analyze runs run_song_analysis, which writes library/<song>/meta.json and analysis.json that every user shares. SECURITY.md's operator row lists analysis jobs over the shared library.
- Impact: Any signed in user can rewrite shared analysis for catalog songs from the Library Atlas Analyze button, while `analyze-missing` on the same page is operator only. Either the doc or the gate is wrong.
- Fix sketch: Decide the intended gate: add Depends(require_operator) to /analyze and /ai/tokenize, or correct SECURITY.md.

### DOC-06 The classic engine's docstring calls it byte faithful

- Severity: low. Evidence: confirmed by reading.
- Where: `scripts/core/classic_engine/__init__.py` (line 5): `(analysis → transition planning → rendering → mastering), kept byte-for-byte`
- Symptom: The docstring says renders sound exactly like the originals. They do not since e251f22, which flipped the tempo ratio and the `render_chain` pre stretch. `DEVELOPING.md` and `config.yaml` say so, and `DEVELOPING.md` names the four commits that edited the package.
- Impact: Someone who reads only the package believes that classic reproduces the reference renders.
- Fix sketch: Reword the docstring once classic work is in scope; the package is frozen.

## Fixed, id still cited

These are fixed in the code. `RULES.md` or `CLAUDE.md` still names the id, and only the owner edits those two files, so the heading stays until they no longer name it. Then delete the entry.

### OPS-02 Fixed: `POST /library/storage/prune` previews by default and deletes only with `dry_run=false`

### OPS-08 Fixed: importing `scripts/api/jobs.py` changes no row; the server startup rolls back orphans

### OPS-10 Fixed: `tests/conftest.py` drops an exported `DATABASE_URL`

### MX-32 Fixed: `GET /library/similar/{name}` and `GET /recommend/{name}` write nothing

### DOC-07 Fixed: `app/README.md` names `app/STATUS.md` as the live ledger
