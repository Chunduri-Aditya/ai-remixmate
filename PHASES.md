# PHASES

_Milestones for the `hosted-app` branch, one at a time. Committed. No dates: a box is ticked only when its evidence exists, and every tick below points at the `app/STATUS.md` section or commit that records it. `app/STATUS.md` stays the ledger for the hosted migration; this file indexes it and adds the fix passes that follow the repo map. Numbers live in their sources, next to the command that produced them._

## Hosted migration (from `app/STATUS.md`, "Phase ledger")

### Phase 0: Guardrails (test isolation)
- [x] Every pytest run isolates storage unless a test opts out. Evidence: `304da7e`, `52cd9ad`, `a4e8b50`; `tests/test_storage_isolation.py`.

### Phase 1: Catalog teardown and enforced CC gate
- [x] Code: teardown, licence gate, ingest guards, mix credits. Evidence: `3d06bf2` `2f2833f` `f6c0c6c` `8c4f204` `46aa166` `dbe2db1` `cc9de1a`, hardened in `42dfd79` and `664a18a`.
- [ ] Live catalog fill to the floor. Blocked: ccMixter refuses content downloads (`app/STATUS.md`, "Honest gaps", catalog item). See "Now".

### Phase 2: Guard generative routes and slim the image
- [x] Evidence: `f27aecb`; `tests/test_generative_gate.py`, `tests/test_root_route.py`, `tests/test_generative_urls.py`.

### Phase 3: User contextvar and per user data
- [x] Evidence: `653633a` (3a), `4a40867` (3b); `tests/test_user_scope.py`, `tests/test_crate_keys.py`.

### Phase 4: Auth and tenancy (Supabase)
- [x] Code: backend `d8b510b`, frontend `9068435`, local JWKS tool `32bceb4`; `tests/test_auth.py`, `tests/test_tenancy_jobs.py`, `tests/test_local_jwks.py`.
- [ ] Live Supabase project and a two account isolation run through the real login UI (`app/STATUS.md`, "Honest gaps", Supabase item).

### Phase 5: SQLite to Postgres (jobs, crates, feedback)
- [x] Code: `e4e894d` (jobs), `cd0ccc8` (crates, feedback); `scripts/core/db.py`; the container run is recorded in the Phase 5 verify block of `app/DEPLOYMENT_PLAN.md`.
- [ ] Managed Postgres run (`app/STATUS.md`, "Honest gaps", managed Postgres item).

### Phase 6: Per user mix retention
- [x] Evidence: `b8317f2`, `a0d3a30`; `tests/test_mix_retention.py`, `tests/test_lifespan.py`.

### Phase 7: Deploy and infra
- [x] Code: `8dbfe81`, `fb1a5f9`, `9c3fcae`, `a4e8b50`, `13a6d0f`, systemd proxy header flag in `074090b`; `tests/test_deploy_scripts.py`, `tests/test_live_verify.py`.
- [ ] Live box, volume, DNS and Cloudflare Pages; `/health/ready` from the public internet, a restart drain, a `pg_dump` restore, CI green on a PR. Runbook: `app/deploy/PROVISION.md` (`app/STATUS.md`, "Honest gaps").

### Phase 8: Legal and product surface
- [x] Code: `2919ec2`, `a0d3a30`, `0f4b1f3`; `tests/test_legal_phase8.py`, `tests/test_account_lifecycle.py`, `tests/test_admin_takedown.py`.
- [ ] SMTP delivery of DMCA email; until `REMIXMATE_SMTP_*` is set the send is a logged stub (`app/STATUS.md`, "Honest gaps", SMTP item).

### Phase 9: Hardening run
- [x] Commits `52cd9ad` to `2cc961d`; the table in `app/STATUS.md` "Phase 9: hardening" names the guarding test per commit and marks the CI, image, `pre-commit`, dependency bump, proxy flag, docs and ruff commits as guarded only by a gate or by nothing. Last recorded gate results: `app/STATUS.md` "Green bar right now" (measured at `bd1c446`, not rerun for this file).

## Now
Open decisions recorded in `app/STATUS.md` ("Honest gaps") and `SHOWCASE.md` ("Branches", "Known gaps"). None is a code change the agent can make alone.

- [ ] Catalog source: ccMixter refuses every content download, so growing the catalog needs another fetch path or source.
- [ ] Provisioning: Supabase, the VPS, DNS, Cloudflare Pages, SMTP and managed Postgres are operator work with a monthly cost.
- [ ] Push `hosted-app`, run CI on a PR, merge. `main` still carries the old download path with no auth and is not merged with `hosted-app`.
- [ ] Licence file: `LICENSE` is MIT in a private repo meant for sale; a proprietary notice is undecided.
- [ ] Frontend advisory: the `npm audit` findings in `react-router` are fixed only by the `react-router-dom` 7 major.
- [ ] Torch upgrade: `requirements.txt` pins `torch` and `torchaudio` together, coupled to Demucs.
- [ ] Library full mixes: a prune call during the hosted checks removed most `full_enhanced.wav` files with no backup; renders, recommend and the index read stems. The route now previews by default and the Operations page asks a second time (`tests/test_ops_fixes.py`); the lost files are not back.
- [ ] Tier 3 engine items, not started: stem similarity on the transition windows (MX-58); "bridge intensity applied once" has no backlog id.

## Next: UI fix pass
High and medium UI ids from `docs/agents/BACKLOG.md`, in its rank order. Rules for every item: the fix starts with a test that fails on the current code and passes after it; an item marked unproven needs a repro first; the fixing commit deletes the item from the backlog and its id from the maps. Frontend commands: `DEVELOPING.md`, "Commands".


## Next: mixing fix pass
High and medium MX ids from `docs/agents/BACKLOG.md`, in its rank order. Same rules as the UI pass. The classic engine under `scripts/core/classic_engine/` is kept frozen (the MX-11 and MX-21 fix sketches), so those two wait until classic work is in scope. Theory for the checks: `docs/DJ_THEORY.md`.

- [ ] MX-09. Decide first whether chains use stems (the backlog item says so). Check: a chain over songs with stems takes the stem path, or the dead branch and its docstring are removed. Traps: `scripts/core/classic_engine/dj_engine.py::DJEngine.render_chain` takes no `stems_dirs` and `tests/test_render_e2e.py::test_chain_stops_between_songs_once_cancelled` runs chains on classic, so pass the argument only on the current engine; the branch gate in `scripts/core/dj_engine.py::DJEngine.render_chain` is `is_dir()` on the song dir, so pass None for a song without stems; the branch gets no transition effect, bridge beat or stem blend confidence gate.
- [ ] MX-11 (classic, frozen). Check: a clash shortened classic plan puts the bass swap at the midpoint of the shortened transition.
- [ ] MX-69. Changes the bars of real songs too, so it needs a listening test. Check: on both sample songs of `scripts/demo.py` every bar the tracker finds is within 40 ms of a true bar.
- [ ] MX-21 (unproven, classic, frozen). Check: a signal limited to the ceiling is not flagged as clipping.

## Later
- Every OPS, DOC and low severity item, and anything above not yet picked up: `docs/agents/BACKLOG.md`.
