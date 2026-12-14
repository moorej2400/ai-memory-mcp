"""Tests for the shared local model host. A fake backend replaces the model."""

from __future__ import annotations

import json
import os
import shutil
import socket
import stat
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from ai_memory_mcp import model_host as mh
from ai_memory_mcp.config import Settings
from ai_memory_mcp.rerank import (
    CrossEncoderReranker,
    NullReranker,
    RerankerUnavailable,
    create_reranker,
)

POSIX = os.name != "nt"
SOURCE_ROOT = Path(mh.__file__).resolve().parents[1]

FAKE_HOST = f'''
import os, sys, time
sys.path.insert(0, {str(SOURCE_ROOT)!r})
from ai_memory_mcp import model_host
from ai_memory_mcp.rerank import RerankerUnavailable


class FakeBackend:
    name = "gte"

    def __init__(self, settings):
        self.model = settings.reranker_model

    def score(self, query, documents):
        if query == "warm-up" and self.model == "fake/slow-warm":
            time.sleep(1.2)
        if query == "crash":
            os._exit(17)
        if query == "sleep":
            time.sleep(30)
        if query == "unavailable":
            raise RerankerUnavailable("The fake backend is not installed.")
        words = set(query.lower().split())
        return [float(sum(word in words for word in d.lower().split())) for d in documents]


sys.exit(model_host.serve_main(sys.argv[1:], backend_factory=FakeBackend))
'''


@pytest.fixture
def state_dir(tmp_path: Path):
    # A Unix socket path must stay short, so use a short private directory.
    base = Path("/tmp") if POSIX and Path("/tmp").is_dir() else tmp_path
    directory = Path(tempfile.mkdtemp(prefix="amh-", dir=base))
    yield directory
    paths = mh.HostPaths.for_state_dir(directory)
    if mh.host_running(paths):
        mh.ModelHostClient(_settings(directory)).stop()
    shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture
def fake_script(tmp_path: Path) -> Path:
    path = tmp_path / "fake_model_host.py"
    path.write_text(FAKE_HOST, encoding="utf-8")
    return path


def _settings(state_dir: Path, **overrides) -> Settings:
    values = dict(
        memory_root=state_dir / "vault",
        state_dir=state_dir,
        graph_path=state_dir / "graph.json",
        reranker="gte",
        reranker_model="fake/model-a",
        model_host="auto",
        model_host_idle_seconds=60.0,
        model_host_timeout_seconds=10.0,
    )
    values.update(overrides)
    return Settings(**values)


def _client(settings: Settings, script: Path, **kwargs) -> mh.ModelHostClient:
    return mh.ModelHostClient(
        settings,
        command=lambda arguments: [sys.executable, str(script), *arguments],
        **kwargs,
    )


def _reranker(settings: Settings, script: Path, **kwargs) -> mh.HostedReranker:
    return mh.HostedReranker(settings, client=_client(settings, script, **kwargs))


def _host_pid(state_dir: Path) -> int:
    endpoint = mh._read_endpoint(mh.HostPaths.for_state_dir(state_dir))
    assert endpoint is not None
    return int(endpoint["pid"])


def _wait_until(predicate, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


DOCUMENTS = ["alpha beta", "gamma", "beta gamma delta"]


# ---------------------------------------------------------------------------
# Factory and configuration
# ---------------------------------------------------------------------------
def test_factory_selects_hosted_or_in_process(state_dir: Path) -> None:
    hosted = create_reranker(_settings(state_dir))
    assert isinstance(hosted, mh.HostedReranker)
    assert hosted.name == "gte"
    # One instance per process for a state directory and fingerprint.
    assert create_reranker(_settings(state_dir)) is hosted
    in_process = create_reranker(_settings(state_dir, model_host="off"))
    assert isinstance(in_process, CrossEncoderReranker)
    assert in_process.model_name == "fake/model-a"
    assert in_process._model is None
    # The host constructs its backend through the same factory.
    assert isinstance(create_reranker(_settings(state_dir), in_process=True), CrossEncoderReranker)
    assert isinstance(create_reranker(_settings(state_dir, reranker="none")), NullReranker)
    with pytest.raises(ValueError):
        create_reranker(_settings(state_dir, model_host="sometimes"))
    # A Settings object made in code keeps the in-process behavior.
    assert Settings(memory_root=state_dir, state_dir=state_dir, graph_path=state_dir).model_host == "off"


def test_settings_read_model_host_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "AI_MEMORY_MODEL_HOST",
        "AI_MEMORY_MODEL_HOST_IDLE_SECONDS",
        "AI_MEMORY_MODEL_HOST_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)
    defaults = Settings.from_env()
    assert defaults.model_host == "auto"
    assert defaults.model_host_idle_seconds == 900.0
    assert defaults.model_host_timeout_seconds == 20.0
    monkeypatch.setenv("AI_MEMORY_MODEL_HOST", "OFF")
    monkeypatch.setenv("AI_MEMORY_MODEL_HOST_IDLE_SECONDS", "120")
    monkeypatch.setenv("AI_MEMORY_MODEL_HOST_TIMEOUT_SECONDS", "5")
    configured = Settings.from_env()
    assert (configured.model_host, configured.model_host_idle_seconds) == ("off", 120.0)
    assert configured.model_host_timeout_seconds == 5.0
    monkeypatch.setenv("AI_MEMORY_MODEL_HOST", "maybe")
    with pytest.raises(ValueError):
        Settings.from_env()
    monkeypatch.setenv("AI_MEMORY_MODEL_HOST", "auto")
    monkeypatch.setenv("AI_MEMORY_MODEL_HOST_IDLE_SECONDS", "1")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_fingerprint_follows_reranker_settings(state_dir: Path) -> None:
    first = mh.model_spec(_settings(state_dir))
    assert first == {
        "reranker": "gte",
        "reranker_mlx_memory_limit_mb": 4096,
        "reranker_model": "fake/model-a",
    }
    other = mh.model_spec(_settings(state_dir, reranker_model="fake/model-b"))
    assert mh.host_fingerprint(first) != mh.host_fingerprint(other)
    # Settings that do not select the model do not change the fingerprint.
    deeper = mh.model_spec(_settings(state_dir, rerank_depth=5))
    assert mh.host_fingerprint(first) == mh.host_fingerprint(deeper)


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------
def test_start_score_status_and_stop(state_dir: Path, fake_script: Path) -> None:
    settings = _settings(state_dir)
    reranker = _reranker(settings, fake_script)
    assert reranker.score("beta gamma", DOCUMENTS) == [1.0, 1.0, 2.0]
    assert reranker.score("anything", []) == []
    paths = mh.HostPaths.for_state_dir(state_dir)
    assert mh.host_running(paths)
    status = reranker.client.status()
    assert status["running"] is True
    assert status["fingerprint_matches"] is True
    assert status["host"]["pid"] == _host_pid(state_dir)
    assert status["host"]["requests"] >= 1
    assert status["host"]["spec"]["reranker_model"] == "fake/model-a"
    assert reranker.client.stop() is True
    assert not mh.host_running(paths)
    assert not paths.endpoint.exists()
    assert not paths.socket.exists()
    assert reranker.client.status() == {
        "running": False,
        "state_dir": str(paths.root),
        "expected_fingerprint": reranker.client.fingerprint,
    }


def test_two_clients_share_one_host(state_dir: Path, fake_script: Path) -> None:
    settings = _settings(state_dir)
    pids: list[int] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            reranker = _reranker(settings, fake_script)
            assert reranker.score("gamma", DOCUMENTS) == [0.0, 1.0, 1.0]
            pids.append(_host_pid(state_dir))
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    assert not errors
    assert len(pids) == 4 and len(set(pids)) == 1
    # A later client finds the same host and does not start another one.
    second = _reranker(settings, fake_script)
    second.score("alpha", DOCUMENTS)
    assert _host_pid(state_dir) == pids[0]


def test_idle_host_stops_and_removes_its_endpoint(state_dir: Path, fake_script: Path) -> None:
    settings = _settings(state_dir, model_host_idle_seconds=0.5)
    reranker = _reranker(settings, fake_script)
    reranker.score("alpha", DOCUMENTS)
    paths = mh.HostPaths.for_state_dir(state_dir)
    assert _wait_until(lambda: not mh.host_running(paths), 6.0)
    assert not paths.endpoint.exists()
    # The next request starts a new host.
    assert reranker.score("alpha", DOCUMENTS) == [1.0, 0.0, 0.0]


def test_fingerprint_mismatch_restarts_the_host(state_dir: Path, fake_script: Path) -> None:
    first = _reranker(_settings(state_dir), fake_script)
    first.score("alpha", DOCUMENTS)
    first_pid = _host_pid(state_dir)
    second = _reranker(_settings(state_dir, reranker_model="fake/model-b"), fake_script)
    assert second.score("alpha", DOCUMENTS) == [1.0, 0.0, 0.0]
    endpoint = mh._read_endpoint(mh.HostPaths.for_state_dir(state_dir))
    assert endpoint is not None
    assert endpoint["pid"] != first_pid
    assert endpoint["fingerprint"] == second.client.fingerprint
    assert endpoint["spec"]["reranker_model"] == "fake/model-b"
    assert _wait_until(lambda: not mh.platform_paths.pid_is_running(first_pid) or _is_zombie(first_pid))


def _is_zombie(pid: int) -> bool:
    # The test process started the host, so an exited host stays a zombie
    # until the next reap.
    mh._reap_children()
    return not mh.platform_paths.pid_is_running(pid)


def test_stale_endpoint_and_socket_are_replaced(state_dir: Path, fake_script: Path) -> None:
    paths = mh.HostPaths.for_state_dir(state_dir)
    paths.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    stale = {
        "protocol": mh.PROTOCOL_VERSION,
        "pid": 999_999,
        "fingerprint": "stale",
        "family": "unix",
        "address": str(paths.socket),
    }
    paths.endpoint.write_text(json.dumps(stale), encoding="utf-8")
    paths.socket.write_text("", encoding="utf-8")
    reranker = _reranker(_settings(state_dir), fake_script)
    assert reranker.score("alpha", DOCUMENTS) == [1.0, 0.0, 0.0]
    assert _host_pid(state_dir) != 999_999


# ---------------------------------------------------------------------------
# Failures fall back without a hang
# ---------------------------------------------------------------------------
def test_host_crash_raises_unavailable_and_next_request_recovers(
    state_dir: Path, fake_script: Path
) -> None:
    reranker = _reranker(_settings(state_dir), fake_script)
    reranker.score("alpha", DOCUMENTS)
    crashed_pid = _host_pid(state_dir)
    started = time.monotonic()
    with pytest.raises(RerankerUnavailable):
        reranker.score("crash", DOCUMENTS)
    assert time.monotonic() - started < 5
    assert reranker.score("alpha", DOCUMENTS) == [1.0, 0.0, 0.0]
    assert _host_pid(state_dir) != crashed_pid


def test_slow_host_times_out(state_dir: Path, fake_script: Path) -> None:
    reranker = _reranker(_settings(state_dir, model_host_timeout_seconds=1.0), fake_script)
    reranker.score("alpha", DOCUMENTS)
    started = time.monotonic()
    with pytest.raises(RerankerUnavailable, match="timeout"):
        reranker.score("sleep", DOCUMENTS)
    assert time.monotonic() - started < 2.5


def test_start_failure_falls_back_and_cools_down(state_dir: Path) -> None:
    settings = _settings(state_dir)
    client = mh.ModelHostClient(
        settings,
        command=lambda arguments: [sys.executable, "-c", "import sys; sys.exit(5)"],
    )
    reranker = mh.HostedReranker(settings, client=client)
    started = time.monotonic()
    with pytest.raises(RerankerUnavailable, match="start_failed"):
        reranker.score("alpha", DOCUMENTS)
    assert time.monotonic() - started < 5
    started = time.monotonic()
    with pytest.raises(RerankerUnavailable, match="start_cooldown"):
        reranker.score("alpha", DOCUMENTS)
    assert time.monotonic() - started < 0.5


def test_backend_unavailable_message_reaches_the_client(
    state_dir: Path, fake_script: Path
) -> None:
    reranker = _reranker(_settings(state_dir), fake_script)
    with pytest.raises(RerankerUnavailable, match="fake backend is not installed"):
        reranker.score("unavailable", DOCUMENTS)


def test_recall_falls_back_when_the_host_fails(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_memory_mcp.artifacts.schema import migrate_artifact_db
    from ai_memory_mcp.service import MemoryService

    vault = tmp_path / "vault"
    vault.mkdir()
    bodies = {
        "Alpha": "The harbor crane schedule uses a weekly plan.",
        "Beta": "The harbor crane schedule notes. Kiwi kiwi kiwi.",
        "Gamma": "The harbor crane schedule archive. Kiwi.",
    }
    for name, body in bodies.items():
        (vault / f"{name}.md").write_text(
            f"---\nmemory_id: mem-{name.lower()}\ntitle: {name}\nstatus: active\n---\n\n"
            f"# {name}\n\n{body}\n",
            encoding="utf-8",
        )
    settings = Settings(
        memory_root=vault,
        state_dir=state_dir,
        graph_path=tmp_path / "graph.json",
        embedding_provider="hashed",
        audit_logging_enabled=False,
        log_dir=tmp_path / "logs",
        artifact_db=tmp_path / "artifacts.sqlite3",
        artifact_objects_dir=tmp_path / "objects",
        artifact_backup_dir=tmp_path / "backups",
        reranker="gte",
        model_host="auto",
    )
    migrate_artifact_db(settings)
    assert MemoryService(settings).sync().ok
    failing = mh.HostedReranker(
        settings,
        client=mh.ModelHostClient(
            settings,
            command=lambda arguments: [sys.executable, "-c", "import sys; sys.exit(5)"],
        ),
    )
    from ai_memory_mcp.service import MemoryService as Service

    monkeypatch.setattr(Service, "_reranker", lambda self: failing)
    response = Service(settings).recall("schedule for the harbor crane", limit=2)
    assert len(response.evidence) == 2
    assert "reranker_unavailable" in response._execution_state.reason_codes


# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------
def test_connection_without_the_key_is_rejected(state_dir: Path, fake_script: Path) -> None:
    reranker = _reranker(_settings(state_dir), fake_script)
    reranker.score("alpha", DOCUMENTS)
    paths = mh.HostPaths.for_state_dir(state_dir)
    endpoint = mh._read_endpoint(paths)
    assert endpoint is not None
    # A wrong key fails the handshake.
    with pytest.raises(mh.ModelHostError) as caught:
        mh._connect(endpoint, b"\x00" * 32, time.monotonic() + 3)
    assert caught.value.code in {"closed", "auth_failed"}
    # A request without a handshake gets no answer.
    if endpoint["family"] == "unix":
        raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        raw.connect(endpoint["address"])
    else:
        raw = socket.create_connection(("127.0.0.1", endpoint["address"]))
    raw.settimeout(3)
    with raw:
        challenge = mh._recv_frame(raw, 4096)
        assert "nonce" in challenge and "fingerprint" not in challenge
        mh._send_frame(raw, {"op": "score", "query": "alpha", "documents": DOCUMENTS})
        assert raw.recv(16) == b""
    status = reranker.client.status()
    assert status["host"]["rejected_connections"] == 2
    # A client with the key still works.
    assert reranker.score("alpha", DOCUMENTS) == [1.0, 0.0, 0.0]


def test_client_rejects_a_host_without_the_key() -> None:
    """A process on a reused port cannot read queries: it cannot prove the key."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(5)
    received: list[dict] = []

    def rogue() -> None:
        connection, _ = listener.accept()
        with connection:
            connection.settimeout(5)
            mh._send_frame(connection, {"protocol": mh.PROTOCOL_VERSION, "nonce": "ab" * 16})
            received.append(mh._recv_frame(connection, 4096))
            mh._send_frame(connection, {"ok": True, "mac": "00" * 32, "fingerprint": "x"})
            try:
                received.append(mh._recv_frame(connection, 4096))
            except mh.ModelHostError:
                pass

    thread = threading.Thread(target=rogue)
    thread.start()
    endpoint = {"family": "tcp", "address": listener.getsockname()[1]}
    with pytest.raises(mh.ModelHostError) as caught:
        mh._connect(endpoint, b"\x22" * 32, time.monotonic() + 3)
    thread.join(5)
    listener.close()
    assert caught.value.code == "auth_failed"
    # The rogue host saw only the handshake, never a query.
    assert len(received) == 1 and set(received[0]) == {"nonce", "mac"}


@pytest.mark.skipif(not POSIX, reason="POSIX file modes")
def test_private_files_have_owner_only_modes(state_dir: Path, fake_script: Path) -> None:
    reranker = _reranker(_settings(state_dir), fake_script)
    reranker.score("alpha", DOCUMENTS)
    paths = mh.HostPaths.for_state_dir(state_dir)

    def mode(path: Path) -> int:
        return stat.S_IMODE(path.stat().st_mode)

    assert mode(paths.root) == 0o700
    for path in (paths.token, paths.endpoint, paths.log):
        assert mode(path) == 0o600, path
    assert stat.S_ISSOCK(paths.socket.stat().st_mode)
    assert mode(paths.socket) == 0o600


def test_tcp_transport_binds_loopback_only(state_dir: Path, fake_script: Path) -> None:
    reranker = _reranker(_settings(state_dir), fake_script, transport="tcp")
    assert reranker.score("beta", DOCUMENTS) == [1.0, 0.0, 1.0]
    endpoint = mh._read_endpoint(mh.HostPaths.for_state_dir(state_dir))
    assert endpoint is not None and endpoint["family"] == "tcp"
    assert isinstance(endpoint["address"], int)


@pytest.mark.skipif(not POSIX, reason="Unix socket path limit")
def test_long_state_path_uses_tcp(state_dir: Path, fake_script: Path) -> None:
    deep = state_dir / ("d" * 60) / ("e" * 60)
    reranker = _reranker(_settings(deep), fake_script)
    try:
        assert reranker.score("beta", DOCUMENTS) == [1.0, 0.0, 1.0]
        endpoint = mh._read_endpoint(mh.HostPaths.for_state_dir(deep))
        assert endpoint is not None and endpoint["family"] == "tcp"
    finally:
        reranker.client.stop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_status_and_stop(
    state_dir: Path,
    fake_script: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(state_dir / "vault"))
    monkeypatch.setenv("AI_MEMORY_MCP_STATE_DIR", str(state_dir))
    monkeypatch.setenv("AI_MEMORY_RERANKER", "gte")
    monkeypatch.setenv("AI_MEMORY_RERANKER_MODEL", "fake/model-a")
    assert mh.main(["status"]) == 0
    assert json.loads(capsys.readouterr().out)["running"] is False
    _reranker(_settings(state_dir), fake_script).score("alpha", DOCUMENTS)
    assert mh.main(["status"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["running"] is True
    assert report["fingerprint_matches"] is True
    assert mh.main(["stop"]) == 0
    assert json.loads(capsys.readouterr().out) == {"stopped": True}
    assert not mh.host_running(mh.HostPaths.for_state_dir(state_dir))


def test_hosted_qwen_client_uses_the_qwen_document_text() -> None:
    from types import SimpleNamespace

    from ai_memory_mcp.model_host import HostedReranker
    from ai_memory_mcp.rerank_mlx import qwen_document_text

    hosted = HostedReranker(
        SimpleNamespace(reranker="qwen"), client=SimpleNamespace(request=None)
    )
    assert hosted.document_text is qwen_document_text
    gte = HostedReranker(
        SimpleNamespace(reranker="gte"), client=SimpleNamespace(request=None)
    )
    assert not hasattr(gte, "document_text")


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------
def test_relative_state_dir_resolves_before_spawn(
    state_dir: Path, fake_script: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The host process starts with its working directory in model-host/.
    monkeypatch.chdir(state_dir.parent)
    relative = Path(state_dir.name)
    paths = mh.HostPaths.for_state_dir(relative)
    assert paths.root.is_absolute()
    assert paths.root == Path(os.getcwd()) / state_dir.name / mh.HOST_DIRECTORY_NAME
    reranker = _reranker(
        _settings(relative, model_host_timeout_seconds=3.0), fake_script
    )
    assert reranker.score("beta", DOCUMENTS) == [1.0, 0.0, 1.0]
    assert mh.HostPaths.for_state_dir(state_dir).endpoint.exists()


def test_settings_resolve_relative_state_dir_and_local_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "models" / "local-reranker").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AI_MEMORY_WORK_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("AI_MEMORY_MCP_STATE_DIR", "state")
    monkeypatch.setenv("AI_MEMORY_RERANKER_MODEL", "models/local-reranker")
    settings = Settings.from_env()
    assert settings.state_dir == Path(os.path.abspath(tmp_path / "state"))
    assert settings.reranker_model == str((tmp_path / "models" / "local-reranker").resolve())
    # A model ID that names no local path stays unchanged.
    monkeypatch.setenv("AI_MEMORY_RERANKER_MODEL", " org/remote-model ")
    assert Settings.from_env().reranker_model == "org/remote-model"


def test_model_spec_normalizes_reranker_settings(
    state_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = mh.model_spec(_settings(state_dir))
    assert mh.model_spec(_settings(state_dir, reranker=" GTE ")) == plain
    assert mh.model_spec(_settings(state_dir, reranker_model=" fake/model-a ")) == plain
    local = tmp_path / "local-model"
    local.mkdir()
    monkeypatch.chdir(tmp_path)
    spec = mh.model_spec(_settings(state_dir, reranker_model="local-model"))
    assert spec["reranker_model"] == str(local.resolve())


def test_start_waits_for_a_stopping_host_then_spawns(
    state_dir: Path, fake_script: Path
) -> None:
    """A host that removed its endpoint but still holds the lock is stopping."""
    paths = mh.HostPaths.for_state_dir(state_dir)
    mh._ensure_private_directory(paths.root)
    handle = paths.lock.open("a+b")
    assert mh._try_lock(handle)
    assert mh.host_running(paths) and mh._read_endpoint(paths) is None

    def release() -> None:
        time.sleep(0.4)
        mh._unlock(handle)
        handle.close()

    releaser = threading.Thread(target=release)
    releaser.start()
    try:
        reranker = _reranker(
            _settings(state_dir, model_host_timeout_seconds=8.0), fake_script
        )
        started = time.monotonic()
        assert reranker.score("alpha", DOCUMENTS) == [1.0, 0.0, 0.0]
        assert time.monotonic() - started < 4.0
    finally:
        releaser.join(5)


def test_start_replaces_a_mismatched_endpoint_that_appears_later(
    state_dir: Path, fake_script: Path
) -> None:
    paths = mh.HostPaths.for_state_dir(state_dir)
    mh._ensure_private_directory(paths.root)
    handle = paths.lock.open("a+b")
    assert mh._try_lock(handle)

    def publish_then_release() -> None:
        time.sleep(0.3)
        stale = {
            "protocol": mh.PROTOCOL_VERSION,
            "pid": 999_999,
            "fingerprint": "other",
            "family": "unix",
            "address": str(paths.socket),
        }
        paths.endpoint.write_text(json.dumps(stale), encoding="utf-8")
        time.sleep(0.3)
        mh._unlock(handle)
        handle.close()

    worker = threading.Thread(target=publish_then_release)
    worker.start()
    try:
        reranker = _reranker(
            _settings(state_dir, model_host_timeout_seconds=8.0), fake_script
        )
        started = time.monotonic()
        assert reranker.score("alpha", DOCUMENTS) == [1.0, 0.0, 0.0]
        assert time.monotonic() - started < 6.0
        assert _host_pid(state_dir) != 999_999
    finally:
        worker.join(5)


def _rogue_host(nonce: str) -> tuple[socket.socket, threading.Thread]:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(5)

    def rogue() -> None:
        try:
            connection, _ = listener.accept()
        except OSError:
            return
        with connection:
            connection.settimeout(3)
            mh._send_frame(connection, {"protocol": mh.PROTOCOL_VERSION, "nonce": nonce})
            try:
                mh._recv_frame(connection, 4096)
            except (mh.ModelHostError, OSError):
                pass

    thread = threading.Thread(target=rogue)
    thread.start()
    return listener, thread


@pytest.mark.parametrize("nonce", ["é" * 32, "zz" * 16, "ab"])
def test_client_rejects_an_invalid_host_nonce(nonce: str) -> None:
    listener, thread = _rogue_host(nonce)
    endpoint = {"family": "tcp", "address": listener.getsockname()[1]}
    try:
        with pytest.raises(mh.ModelHostError) as caught:
            mh._connect(endpoint, b"\x22" * 32, time.monotonic() + 3)
        assert caught.value.code == "protocol_mismatch"
    finally:
        thread.join(5)
        listener.close()


def test_mac_rejects_non_ascii_nonces() -> None:
    with pytest.raises(mh.ModelHostError) as caught:
        mh._mac(b"\x01" * 32, "client", "é" * 32, "ab" * 16)
    assert caught.value.code == "protocol_mismatch"


def test_host_rejects_a_non_ascii_client_nonce(state_dir: Path, fake_script: Path) -> None:
    reranker = _reranker(_settings(state_dir), fake_script)
    reranker.score("alpha", DOCUMENTS)
    endpoint = mh._read_endpoint(mh.HostPaths.for_state_dir(state_dir))
    assert endpoint is not None
    if endpoint["family"] == "unix":
        raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        raw.connect(endpoint["address"])
    else:
        raw = socket.create_connection(("127.0.0.1", endpoint["address"]))
    raw.settimeout(3)
    with raw:
        mh._recv_frame(raw, 4096)
        mh._send_frame(raw, {"nonce": "é" * 32, "mac": "00" * 32})
        assert raw.recv(16) == b""
    status = reranker.client.status()
    assert status["host"]["rejected_connections"] == 1
    assert reranker.score("alpha", DOCUMENTS) == [1.0, 0.0, 0.0]


def test_stop_honors_wait_seconds_for_a_host_that_ignores_sigterm(
    state_dir: Path, tmp_path: Path
) -> None:
    """A host that holds the lock and ignores SIGTERM stops within wait_seconds."""
    paths = mh.HostPaths.for_state_dir(state_dir)
    mh._ensure_private_directory(paths.root)
    script = tmp_path / "stubborn.py"
    script.write_text(
        "import fcntl, json, os, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "root = sys.argv[1]\n"
        "handle = open(os.path.join(root, 'host.lock'), 'a+b')\n"
        "fcntl.flock(handle.fileno(), fcntl.LOCK_EX)\n"
        "endpoint = {'protocol': 1, 'pid': os.getpid(), 'fingerprint': 'x',\n"
        "            'family': 'tcp', 'address': 9}\n"
        "open(os.path.join(root, 'endpoint.json'), 'w').write(json.dumps(endpoint))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    import subprocess

    process = subprocess.Popen([sys.executable, str(script), str(paths.root)])
    try:
        assert _wait_until(lambda: mh._read_endpoint(paths) is not None, 5.0)
        client = mh.ModelHostClient(_settings(state_dir))
        started = time.monotonic()
        assert client.stop(wait_seconds=1.0) is True
        assert time.monotonic() - started < 1.6
        assert process.wait(5) is not None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(5)


@pytest.mark.skipif(not POSIX, reason="POSIX signals")
def test_stop_does_not_signal_a_replaced_endpoint_pid(
    state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = mh.HostPaths.for_state_dir(state_dir)
    mh._ensure_private_directory(paths.root)
    handle = paths.lock.open("a+b")
    assert mh._try_lock(handle)
    first = {
        "protocol": mh.PROTOCOL_VERSION,
        "pid": 424_242,
        "fingerprint": "x",
        "family": "tcp",
        "address": 9,
    }
    paths.endpoint.write_text(json.dumps(first), encoding="utf-8")
    signalled: list[int] = []
    monkeypatch.setattr(mh.os, "kill", lambda pid, sig: signalled.append(pid))
    monkeypatch.setattr(mh.platform_paths, "pid_is_running", lambda pid: True)
    original_wait = mh.ModelHostClient._wait_for_release
    calls = {"count": 0}

    def wait_then_replace(self, deadline):
        calls["count"] += 1
        if calls["count"] == 1:
            # Another client replaced the host during the graceful wait.
            paths.endpoint.write_text(
                json.dumps({**first, "pid": 434_343}), encoding="utf-8"
            )
            return False
        return original_wait(self, min(deadline, time.monotonic() + 0.1))

    monkeypatch.setattr(mh.ModelHostClient, "_wait_for_release", wait_then_replace)
    try:
        assert mh.ModelHostClient(_settings(state_dir)).stop(wait_seconds=0.5) is False
        assert 424_242 not in signalled
    finally:
        mh._unlock(handle)
        handle.close()


@pytest.mark.skipif(not POSIX, reason="POSIX file modes")
def test_host_directory_is_private_before_the_spawn_lock(
    state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = mh.HostPaths.for_state_dir(state_dir)
    seen: list[int] = []
    original = mh.file_lock

    def checking_lock(path, timeout):
        seen.append(stat.S_IMODE(paths.root.stat().st_mode))
        return original(path, timeout)

    monkeypatch.setattr(mh, "file_lock", checking_lock)
    client = mh.ModelHostClient(
        _settings(state_dir),
        command=lambda arguments: [sys.executable, "-c", "import sys; sys.exit(5)"],
    )
    with pytest.raises(mh.ModelHostError):
        client.request("ping", timeout=3.0)
    assert seen == [0o700]


def test_explicit_zero_timeout_is_not_replaced_by_the_default(state_dir: Path) -> None:
    client = mh.ModelHostClient(
        _settings(state_dir, model_host_timeout_seconds=30.0),
        command=lambda arguments: [sys.executable, "-c", "import sys; sys.exit(5)"],
    )
    started = time.monotonic()
    with pytest.raises(mh.ModelHostError) as caught:
        client.request("ping", timeout=0.0)
    # The deadline has passed, so the client does not try to start a host.
    assert caught.value.code == "timeout"
    assert time.monotonic() - started < 1.0


def test_slow_warm_up_keeps_the_idle_host_alive(state_dir: Path, fake_script: Path) -> None:
    settings = _settings(
        state_dir, reranker_model="fake/slow-warm", model_host_idle_seconds=0.3
    )
    client = _client(settings, fake_script)
    client.request("ping")
    paths = mh.HostPaths.for_state_dir(state_dir)
    time.sleep(0.9)
    # The warm-up takes 1.2 s. An idle host must not stop during the warm-up.
    assert mh.host_running(paths)
    assert _wait_until(lambda: not mh.host_running(paths), 5.0)
    log = paths.log.read_text(encoding="utf-8")
    assert "warm-up finished" in log


def test_graceful_stop_drains_active_connections(state_dir: Path) -> None:
    class Fast:
        def __init__(self, _settings):
            pass

        def score(self, query, documents):
            return [0.0 for _ in documents]

    paths = mh.HostPaths.for_state_dir(state_dir)
    server = mh.ModelHostServer(
        paths, spec={}, fingerprint="f", idle_seconds=60.0, backend_factory=Fast
    )
    thread = threading.Thread(target=server.serve)
    thread.start()
    try:
        assert _wait_until(lambda: server.load_seconds is not None, 5.0)
        with server._state_lock:
            server.active += 1
        server.request_stop()
        time.sleep(0.5)
        assert thread.is_alive()
        with server._state_lock:
            server.active -= 1
        thread.join(3)
        assert not thread.is_alive()
    finally:
        server.request_stop()
        thread.join(5)
