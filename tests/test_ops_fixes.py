"""
tests/test_ops_fixes.py — regression tests for the OPS items of the backlog.

Each class names the item it closes (docs/agents/BACKLOG.md, ids are never
reused). Every store and library here is a temp dir.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
import time
import uuid
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import text

from scripts.api import jobs as job_store
from scripts.api.auth import DEFAULT_USER, current_user
from scripts.api.schemas import JobType

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(job_store, "_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setattr(job_store, "_jobs", {})
    job_store._init_db()
    current_user.set(DEFAULT_USER)
    yield
    current_user.set(DEFAULT_USER)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("REMIXMATE_AUTH_ENABLED", raising=False)
    from scripts.api.main import app

    return TestClient(app)  # no context manager: the lifespan is not under test


def _insert_row(job_id: str, status: str, user: str | None = None) -> None:
    meta = '{"user_id": "%s"}' % user if user else "{}"
    with closing(job_store._get_conn()) as conn:
        conn.execute(
            text(
                "INSERT INTO jobs (job_id, status, job_type, created_at, progress, message, meta_json)"
                " VALUES (:i, :s, 'dj_remix', :t, 0.4, 'Running', :m)"
            ),
            {"i": job_id, "s": status, "t": time.time(), "m": meta},
        )
        conn.commit()


def _stored_status(job_id: str) -> str | None:
    with closing(job_store._get_conn()) as conn:
        return conn.execute(
            text("SELECT status FROM jobs WHERE job_id = :i"), {"i": job_id}
        ).scalar()


def _library(tmp_path: Path):
    """Three songs: all stems plus a full mix, a full mix alone, a half split one."""
    from scripts.core.library import LibraryManager

    lib = tmp_path / "library"
    tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(4410) / 44100)).astype(np.float32)
    for name, stems in (("Done", 4), ("Unsplit", 0), ("Half", 2)):
        d = lib / name
        d.mkdir(parents=True)
        (d / "full.wav").write_bytes(b"\x00" * (2 * 1024 * 1024))
        for stem in ("vocals", "drums", "bass", "other")[:stems]:
            sf.write(str(d / f"{stem}.wav"), tone, 44100)
    mgr = LibraryManager(library_dir=lib)
    for name in ("Done", "Unsplit", "Half"):
        mgr.register(name)
    return lib, mgr


def _files(lib: Path) -> set[str]:
    return {str(p.relative_to(lib)) for p in lib.rglob("*") if p.is_file() and p.name != ".index.json"}


class TestAccountPurgeReportsDatabaseFailure:
    """OPS-01: a failed purge must not read as a clean account deletion."""

    def test_purge_raises_and_keeps_the_jobs_in_memory(self, store, monkeypatch):
        job_id = job_store.create_job(JobType.DJ_REMIX, {"user_id": "u1"})

        def _broken():
            raise RuntimeError("database is locked")

        monkeypatch.setattr(job_store, "_get_conn", _broken)
        with pytest.raises(RuntimeError):
            job_store.purge_user_jobs("u1")
        assert job_store.get_job(job_id) is not None

    def test_purge_counts_a_row_once_when_memory_and_database_hold_it(self, store):
        job_store.create_job(JobType.DJ_REMIX, {"user_id": "u1"})
        _insert_row("only-in-db", "done", user="u1")
        _insert_row("someone-else", "done", user="u2")
        assert job_store.purge_user_jobs("u1") == 2
        assert job_store.count_stored_user_jobs("u1") == 0
        assert job_store.count_stored_user_jobs("u2") == 1

    def test_delete_account_is_not_clean_when_a_row_survives(self, store, client, monkeypatch):
        """Memory is empty but the row is still stored: that is user data left behind."""
        from scripts.api.routers import account

        _insert_row("left-behind", "done")
        monkeypatch.setattr(account.job_store, "purge_user_jobs", lambda uid: 0)
        body = client.delete("/account").json()
        assert body["clean"] is False
        assert body["status"] == "partial"


class TestPrunePreview:
    """OPS-02: the prune route deletes only when it is told to."""

    @pytest.fixture
    def library(self, tmp_path, monkeypatch):
        import scripts.core.library as library_mod

        lib, mgr = _library(tmp_path)
        monkeypatch.setattr(library_mod, "get_library_manager", lambda: mgr)
        return lib

    def test_bare_post_deletes_nothing_and_names_what_it_would_delete(self, library, client):
        before = _files(library)
        body = client.post("/library/storage/prune").json()
        assert body == {"pruned": ["Done"], "freed_mb": 2.0, "dry_run": True}
        assert _files(library) == before

    def test_dry_run_false_deletes_exactly_what_the_preview_named(self, library, client):
        preview = client.post("/library/storage/prune").json()
        before = _files(library)
        real = client.post("/library/storage/prune?dry_run=false").json()
        assert real == {**preview, "dry_run": False}
        assert before - _files(library) == {"Done/full.wav"}


class TestEvictPreview:
    """OPS-04: the eviction preview lists what the real run deletes."""

    @pytest.mark.parametrize("target_gb", [0.004, 0.000001])
    def test_preview_equals_the_real_run(self, tmp_path, target_gb):
        lib, mgr = _library(tmp_path)
        before = _files(lib)
        preview = mgr.evict_lru(target_gb=target_gb, dry_run=True)
        assert preview, "a library over its target must have something to evict"
        assert _files(lib) == before
        assert mgr.evict_lru(target_gb=target_gb) == preview
        assert _files(lib) < before


class TestForeignSiteWrites:
    """OPS-03: with auth off, a page on another site cannot send a write."""

    ROUTE = "/library/mixes/sweep"  # user level and a dry run by default: harmless to call

    @pytest.mark.parametrize("origin", [
        "https://evil.example", "null", "http://localhost.evil.example:8000",
        "http://rebound.example:8000",
    ])
    def test_refused(self, client, origin):
        headers = {"Origin": origin, "Host": "rebound.example:8000"}
        assert client.post(self.ROUTE, headers=headers).status_code == 403

    @pytest.mark.parametrize("origin", [
        None, "http://localhost:5173", "http://127.0.0.1:8000", "http://localhost:5199",
    ])
    def test_this_computer_passes(self, client, origin):
        headers = {"Origin": origin} if origin else {}
        assert client.post(self.ROUTE, headers=headers).status_code == 200

    def test_the_cors_allow_list_passes(self, client, monkeypatch):
        monkeypatch.setenv("REMIXMATE_CORS_ORIGINS", "http://192.168.1.20:5173")
        headers = {"Origin": "http://192.168.1.20:5173"}
        assert client.post(self.ROUTE, headers=headers).status_code == 200

    def test_the_vite_page_opened_from_another_device_passes(self, client):
        # Vite's proxy (xfwd) names the host the page was opened under.
        headers = {"Origin": "http://192.168.1.20:5173", "X-Forwarded-Host": "192.168.1.20:5173"}
        assert client.post(self.ROUTE, headers=headers).status_code == 200
        headers["Origin"] = "https://evil.example"
        assert client.post(self.ROUTE, headers=headers).status_code == 403

    def test_reads_are_not_affected(self, client):
        assert client.get("/features", headers={"Origin": "https://evil.example"}).status_code == 200


class TestImportLeavesLiveJobsAlone:
    """OPS-08: loading the store is read only; the server startup rolls back."""

    def test_load_does_not_touch_a_running_row(self, store):
        _insert_row("live", "running")
        job_store._load_from_db()
        assert _stored_status("live") == "running"

    def test_startup_fails_the_orphans_and_only_them(self, store):
        for job_id, status in (("r", "running"), ("p", "pending"), ("d", "done")):
            _insert_row(job_id, status)
        job_store._load_from_db()
        assert job_store.fail_orphaned_jobs() == 2
        assert [_stored_status(i) for i in "rpd"] == ["failed", "failed", "done"]
        assert job_store._status_value(job_store.get_job("r")["status"]) == "failed"

    def test_the_lifespan_calls_it(self):
        source = (ROOT / "scripts/api/main.py").read_text(encoding="utf-8")
        assert re.search(r"^    orphaned = fail_orphaned_jobs\(\)$", source, re.M)


class TestLoopbackByDefault:
    """OPS-09: the documented module entry point does not open the LAN."""

    def test_config_binds_loopback(self):
        import yaml

        from scripts.core.config import ApiConfig

        shipped = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        assert shipped["api"]["host"] == "127.0.0.1"
        assert ApiConfig().host == "127.0.0.1"

    def test_the_image_still_listens_outside_its_container(self):
        lines = (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
        assert "ENV REMIXMATE_API_HOST=0.0.0.0" in lines


def test_pytest_never_reaches_a_hosted_database():
    """OPS-10: conftest drops an exported DATABASE_URL before anything imports."""
    code = (
        "import os, runpy; runpy.run_path('tests/conftest.py'); "
        "print(os.environ.get('DATABASE_URL'))"
    )
    env = {**os.environ, "DATABASE_URL": "postgresql+psycopg://nobody@nowhere/db"}
    env.pop("REMIXMATE_TESTS_USE_REAL_DATA", None)
    import sys

    out = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr[-500:]
    assert out.stdout.split() == ["None"]


class TestIngestName:
    """OPS-05: a name given by the operator ends up as one the API accepts."""

    def test_a_name_with_a_colon_is_stored_under_a_reachable_name(self, tmp_path, monkeypatch):
        import scripts.core.paths as paths
        import scripts.download as dl

        lib = tmp_path / "library"
        lib.mkdir()
        monkeypatch.setattr(dl, "LIBRARY_DIR", lib)
        monkeypatch.setattr(dl, "song_dir", lambda name: lib / name)
        monkeypatch.setattr(dl, "ensure_directories", lambda: None)

        def _download(url, dest, progress_cb=None):
            dest.mkdir(parents=True)
            (dest / "full.wav").write_bytes(b"x")
            return dest / "full.wav"

        monkeypatch.setattr(dl, "_download_audio", _download)
        candidate = dl.CatalogCandidate(
            source="ccmixter", title="T", artist="A", audio_url="https://example.invalid/a.mp3",
            source_url="https://example.invalid/a",
            license_url="http://creativecommons.org/licenses/by/4.0/",
        )
        dl.ingest_track(candidate, name="Artist: Title?", separate=False)
        made = [p.name for p in lib.iterdir() if p.is_dir()]
        assert made == ["Artist Title"]
        assert paths.SONG_NAME_RE.match(made[0])


class TestBackupScript:
    """OPS-06: dumps are private and the password never shows in ps."""

    def test_password_goes_by_environment_and_files_are_private(self, tmp_path):
        bin_dir, app = tmp_path / "bin", tmp_path / "app"
        bin_dir.mkdir()
        (app / "data").mkdir(parents=True)
        fake = bin_dir / "pg_dump"
        fake.write_text('#!/bin/bash\nprintf "%s\\n%s\\n" "$*" "$PGPASSWORD" > "$SEEN"\necho dump\n')
        fake.chmod(0o755)
        seen, backups = tmp_path / "seen", tmp_path / "backups"
        env = {
            "PATH": f"{bin_dir}:/usr/bin:/bin", "SEEN": str(seen), "APP_DIR": str(app),
            "BACKUP_DIR": str(backups),
            "DATABASE_URL": "postgresql+psycopg://remix:p%40ss%2Fw0rd@db.example:5432/remix?sslmode=require",
        }
        out = subprocess.run(
            ["bash", str(ROOT / "app/deploy/backup.sh")], env=env, capture_output=True, text=True, timeout=60,
        )
        assert out.returncode == 0, out.stderr
        argv, password = seen.read_text().splitlines()
        assert argv == "postgresql://remix@db.example:5432/remix?sslmode=require"
        assert password == "p@ss/w0rd"
        made = list(backups.iterdir())
        assert len(made) == 2
        assert {stat.S_IMODE(p.stat().st_mode) for p in made} == {0o600}


class TestDemucsModel:
    """OPS-13 and OPS-14: unknown models are refused, the config decides the default."""

    def test_unknown_model_is_refused(self):
        from scripts.api.schemas import (
            BatchStemSplitRequest,
            InitializeLibraryRequest,
            StemSplitRequest,
        )

        for build in (
            lambda m: StemSplitRequest(song="A", model=m),
            lambda m: BatchStemSplitRequest(model=m),
            lambda m: InitializeLibraryRequest(model=m),
        ):
            assert build("htdemucs_ft").model == "htdemucs_ft"
            with pytest.raises(ValidationError):
                build("htdemucs-ft")

    def test_config_block_reaches_the_demucs_command(self, tmp_path, monkeypatch):
        import scripts.core.audio_source as audio_source
        import scripts.core.paths as paths
        import scripts.core.stems as stems
        from scripts.core.config import cfg

        song = tmp_path / "Song"
        song.mkdir()
        sf.write(str(song / "full.wav"), np.zeros(4410, dtype=np.float32), 44100)
        monkeypatch.setattr(paths, "song_dir", lambda name: song)
        monkeypatch.setattr(audio_source, "resolve_source_file", lambda name: song / "full.wav")
        monkeypatch.setattr(cfg.separation, "model", "mdx_extra")
        monkeypatch.setattr(cfg.separation, "device", "cpu")
        commands = []

        def _run(cmd, **kwargs):
            commands.append(cmd)
            return subprocess.CompletedProcess(cmd, 1, "", "stopped by the test")

        monkeypatch.setattr(stems.subprocess, "run", _run)
        result = stems.separate_song_stems("Song", enhance=False)
        assert result.success is False
        assert len(commands) == 1
        assert commands[0][commands[0].index("-n") + 1] == "mdx_extra"
        assert commands[0][commands[0].index("-d") + 1] == "cpu"


def test_background_sweep_does_not_take_old_session_folders_for_users(tmp_path, monkeypatch):
    """OPS-18: outputs/dj_<id>/ from before per user folders is not a user."""
    from scripts.core import mix_retention, paths

    old = time.time() - 400 * 86_400
    user = str(uuid.uuid4())
    for owner in ("local", user, "dj_1a2b3c4d", "chain_1a2b3c4d", "1a2b3c4d"):
        mix = tmp_path / owner / "dj_0000"
        mix.mkdir(parents=True)
        (mix / "mix.wav").write_bytes(b"x")
        os.utime(mix / "mix.wav", (old, old))
        os.utime(mix, (old, old))
    monkeypatch.setattr(paths, "OUTPUTS_DIR", tmp_path)
    assert set(mix_retention.sweep_all_users()) == {"local", user}
    assert (tmp_path / "dj_1a2b3c4d" / "dj_0000" / "mix.wav").exists()
    assert not (tmp_path / "local" / "dj_0000").exists()
