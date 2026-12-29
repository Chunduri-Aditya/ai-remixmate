"""
tests/test_ui_api_fixes.py — the API half of the UI items of the backlog.

The screens are covered in frontend/src/__tests__/ui_fixes.test.tsx; these
pin what the server sends them. Each test names its item.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from scripts.api import jobs as job_store
from scripts.api.auth import DEFAULT_USER, current_user
from scripts.api.routers import events, library
from scripts.api.schemas import JobStatus, JobType


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("REMIXMATE_AUTH_ENABLED", raising=False)
    current_user.set(DEFAULT_USER)
    from scripts.api.main import app

    return TestClient(app)  # no context manager: the lifespan is not under test


def _job(**over):
    return {
        "job_id": "j1", "status": JobStatus.DONE, "job_type": JobType.DJ_REMIX, "created_at": 1.0,
        "progress": 1.0, "message": "", "meta": {"user_id": "u-1", "song_a": "A", "preview": True}, **over,
    }


def test_ui_10_rest_jobs_carry_meta_without_the_owner():
    assert job_store.job_to_response(_job()).meta == {"song_a": "A", "preview": True}
    assert job_store.job_to_response(_job(meta=None)).meta == {}


def _frames(monkeypatch, coro_fn) -> list[dict]:
    """Run ``coro_fn`` with one connected client and return what it was sent."""
    broadcaster = events.SSEBroadcaster()
    monkeypatch.setattr(events, "broadcaster", broadcaster)

    async def go():
        queue = await broadcaster.subscribe(DEFAULT_USER)
        await coro_fn(broadcaster)
        return [json.loads(queue.get_nowait()) for _ in range(queue.qsize())]

    return asyncio.run(go())


@pytest.mark.parametrize("auth_on", [False, True])
def test_ui_05_heartbeat_has_uptime_and_the_host_only_locally(monkeypatch, auth_on):
    monkeypatch.setattr(events, "auth_enabled", lambda: auth_on)
    monkeypatch.setattr(events, "_machine_profile", {"hostname": "box"})
    (frame,) = _frames(monkeypatch, lambda b: b.send_heartbeat())
    assert isinstance(frame["data"]["uptime_seconds"], int)
    assert ("machine_profile" in frame["data"]) is (not auth_on)


@pytest.mark.parametrize("event, job_type, expected", [
    ("job_completed", "analyze", ["job_completed", "library_changed"]),
    ("job_completed", "separate", ["job_completed", "library_changed"]),
    ("job_completed", "dj_remix", ["job_completed"]),
    ("job_failed", "analyze", ["job_failed"]),
])
def test_ui_34_a_job_that_changed_the_library_says_so(monkeypatch, event, job_type, expected):
    frames = _frames(monkeypatch, lambda _b: events.emit_job_event(event, {"type": job_type, "meta": {}}))
    assert [f["type"] for f in frames] == expected


def test_ui_34_deleting_a_song_says_so(client, tmp_path, monkeypatch):
    (tmp_path / "Gone").mkdir()
    sent = []

    async def record():
        sent.append(True)

    class Manager:
        def unregister(self, name):
            pass

    monkeypatch.setattr(library, "emit_library_changed", record)
    monkeypatch.setattr(library, "_require_song", lambda name: tmp_path / name)
    monkeypatch.setattr("scripts.core.library.get_library_manager", Manager)
    assert client.delete("/library/Gone").json() == {"deleted": "Gone"}
    assert sent == [True]


def test_ui_35_credits_are_text_and_mixes_are_audio(client, tmp_path, monkeypatch):
    out = tmp_path / "dj_abc"
    out.mkdir()
    for name in ("mix.wav", "CREDITS.txt", "manifest.json"):
        (out / name).write_bytes(b"x")
    monkeypatch.setattr(library, "user_outputs_dir", lambda: tmp_path)
    kinds = {n: client.get(f"/outputs/dj_abc/{n}").headers["content-type"].split(";")[0]
             for n in ("mix.wav", "CREDITS.txt", "manifest.json")}
    assert kinds == {"mix.wav": "audio/wav", "CREDITS.txt": "text/plain", "manifest.json": "application/json"}


def test_ui_37_the_song_list_can_skip_the_size_walk(client, tmp_path, monkeypatch):
    (tmp_path / "Song").mkdir()
    (tmp_path / "Song" / "full.wav").write_bytes(b"0" * 1024)
    monkeypatch.setattr(library, "LIBRARY_DIR", tmp_path)
    stats = client.get("/library?sizes=false").json()["stats"]
    assert (stats["total_songs"], stats["total_size_gb"], stats["within_cap"]) == (1, None, None)
    stats = client.get("/library").json()["stats"]
    assert (stats["total_size_gb"], stats["within_cap"]) == (0.0, True)
