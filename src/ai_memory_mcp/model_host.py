"""Shared local model host: one sidecar process that owns model instances.

Recall workers retire after a fixed number of requests, and each worker that
loads a model pays the load time and the memory again. The model host loads a
model once and serves all recall workers of one state directory.

Transport
    The host listens on a Unix domain socket in the private state directory.
    On Windows, and when the socket path is longer than the platform limit,
    the host listens on a random loopback TCP port. The standard library has
    no portable connect and read timeouts for ``multiprocessing.connection``,
    so this module uses plain sockets with length-prefixed JSON frames. Each
    socket operation has a strict timeout.

Authentication
    The host writes a new random token to a ``0600`` file at each start. Both
    sides prove that they know the token with an HMAC-SHA256 challenge and
    response before the client sends a query. The client also checks the
    proof of the host, so another process on a reused TCP port cannot read
    queries.

Lifecycle
    The first client that needs the host starts it as a detached process. A
    lock file that the host holds for its lifetime enforces one host for each
    state directory, and the operating system releases the lock when the host
    stops or crashes. The host stops after an idle timeout. The endpoint file
    records a fingerprint of the model configuration and of the code, and a
    client never sends a request to a host with a different fingerprint.

Operations
    ``score`` reranks documents. ``embed`` is reserved for a later embedding
    backend. ``status``, ``ping``, and ``shutdown`` support the CLI.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import os
import secrets
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import constants, platform_paths
from .audit import file_lock
from .config import resolve_local_model
from .rerank import Reranker, RerankerUnavailable, create_reranker

PROTOCOL_VERSION = 1
HOST_DIRECTORY_NAME = "model-host"
# macOS limits sun_path to 104 bytes and Linux to 108, both with the NUL.
_UNIX_PATH_LIMIT = 100
_MAX_FRAME_BYTES = 4 * 1024 * 1024
_MAX_HANDSHAKE_BYTES = 4096
_MAX_DOCUMENTS = 512
_CONNECT_TIMEOUT_SECONDS = 2.0
_HOST_IO_TIMEOUT_SECONDS = 10.0
_HOST_LOCK_WAIT_SECONDS = 2.0
_STOP_WAIT_SECONDS = 5.0
_START_FAILURE_COOLDOWN_SECONDS = 30.0
_ENDPOINT_CHECK_SECONDS = 2.0
_DRAIN_SECONDS = 1.0
_NONCE_MIN_LENGTH = 16
_NONCE_MAX_LENGTH = 128
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_LOG_ROTATE_BYTES = 1_000_000
_TOKEN_BYTES = 32

LOGGER = logging.getLogger("ai_memory_mcp.model_host")


class ModelHostError(RuntimeError):
    """The model host cannot serve a request. ``code`` is a stable reason."""

    def __init__(self, code: str, message: str = ""):
        super().__init__(message or code)
        self.code = code


# ---------------------------------------------------------------------------
# Paths, specification, and fingerprint
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class HostPaths:
    root: Path

    @classmethod
    def for_state_dir(cls, state_dir: Path) -> "HostPaths":
        # The host process starts in model-host/, so a relative path would
        # name another directory there. abspath keeps symlinks, which keeps
        # the Unix socket path as short as the configured path.
        absolute = Path(os.path.abspath(os.path.expanduser(os.fspath(state_dir))))
        return cls(absolute / HOST_DIRECTORY_NAME)

    @property
    def lock(self) -> Path:
        return self.root / "host.lock"

    @property
    def spawn_lock(self) -> Path:
        return self.root / "spawn.lock"

    @property
    def endpoint(self) -> Path:
        return self.root / "endpoint.json"

    @property
    def token(self) -> Path:
        return self.root / "token"

    @property
    def socket(self) -> Path:
        return self.root / "host.sock"

    @property
    def log(self) -> Path:
        return self.root / "host.log"


def model_spec(settings: Any) -> dict[str, Any]:
    """Return the settings that select and configure the hosted models.

    Every ``reranker`` and ``reranker_*`` field is part of the specification,
    so a new backend option changes the fingerprint without a change here.
    The backend name and model are normalized as ``Settings.from_env`` does,
    so a ``Settings`` object made in code gets the same fingerprint. A model
    that names an existing local path becomes absolute, because the host
    process starts in another working directory.
    """
    names = getattr(settings, "__dataclass_fields__", None) or vars(settings)
    spec: dict[str, Any] = {}
    for name in sorted(names):
        if name == "reranker" or name.startswith("reranker_"):
            value = getattr(settings, name)
            if isinstance(value, Path):
                value = str(value)
            if isinstance(value, tuple):
                value = list(value)
            if name == "reranker" and isinstance(value, str):
                value = value.strip().casefold() or "none"
            if name == "reranker_model" and isinstance(value, str):
                value = resolve_local_model(value)
            spec[name] = value
    return spec


_CODE_DIGEST: str | None = None


def _code_digest() -> str:
    """Hash the host and backend modules, so new code starts a new host."""
    global _CODE_DIGEST
    if _CODE_DIGEST is None:
        digest = hashlib.sha256()
        package = Path(__file__).resolve().parent
        for path in sorted(
            [package / "constants.py", package / "rerank.py", package / "model_host.py"]
        ):
            try:
                digest.update(path.name.encode("utf-8"))
                digest.update(path.read_bytes())
            except OSError:
                continue
        _CODE_DIGEST = digest.hexdigest()
    return _CODE_DIGEST


def host_fingerprint(spec: dict[str, Any]) -> str:
    payload = {
        "protocol": PROTOCOL_VERSION,
        "code": _code_digest(),
        "prefix": sys.prefix,
        "spec": spec,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Private files
# ---------------------------------------------------------------------------
def _ensure_private_directory(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name != "nt":
        path.chmod(0o700)


def _write_private(path: Path, data: bytes) -> None:
    """Write a 0600 file atomically. Readers never see a partial file."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_endpoint(paths: HostPaths) -> dict[str, Any] | None:
    try:
        payload = json.loads(paths.endpoint.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if not isinstance(payload.get("pid"), int) or not isinstance(
        payload.get("fingerprint"), str
    ):
        return None
    if payload.get("family") not in {"unix", "tcp"}:
        return None
    return payload


def _read_token(paths: HostPaths) -> bytes:
    try:
        token = paths.token.read_text(encoding="ascii").strip()
        return bytes.fromhex(token)
    except (OSError, ValueError) as exc:
        raise ModelHostError("no_token", "The model host token is not readable.") from exc


def _remove_if_owned(paths: HostPaths, pid: int) -> None:
    endpoint = _read_endpoint(paths)
    if endpoint is not None and endpoint.get("pid") != pid:
        return
    for path in (paths.endpoint, paths.socket):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Host lock
# ---------------------------------------------------------------------------
def _try_lock(handle: Any) -> bool:
    if os.name == "nt":
        import msvcrt

        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(handle: Any) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def host_running(paths: HostPaths) -> bool:
    """Return whether a live host holds the host lock of ``paths``.

    The lock, not the process ID, is the authority: the operating system
    releases it when the host stops, and a zombie process does not hold it.
    """
    if not paths.lock.exists():
        return False
    try:
        handle = paths.lock.open("a+b")
    except OSError:
        return False
    try:
        if _try_lock(handle):
            _unlock(handle)
            return False
        return True
    finally:
        handle.close()


# ---------------------------------------------------------------------------
# Framing and authentication
# ---------------------------------------------------------------------------
def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ModelHostError("timeout", "The model host did not answer in time.")
    return remaining


def _recv_exact(sock: socket.socket, length: int, deadline: float | None) -> bytes:
    chunks: list[bytes] = []
    remaining = length
    while remaining:
        if deadline is not None:
            sock.settimeout(_remaining(deadline))
        try:
            chunk = sock.recv(min(remaining, 65536))
        except socket.timeout as exc:
            raise ModelHostError("timeout", "The model host did not answer in time.") from exc
        if not chunk:
            raise ModelHostError("closed", "The model host closed the connection.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_frame(
    sock: socket.socket, maximum: int, deadline: float | None = None
) -> dict[str, Any]:
    (length,) = struct.unpack(">I", _recv_exact(sock, 4, deadline))
    if length > maximum:
        raise ModelHostError("too_large", "A model host message exceeded its size limit.")
    raw = _recv_exact(sock, length, deadline)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ModelHostError("invalid", "A model host message is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise ModelHostError("invalid", "A model host message is not an object.")
    return payload


def _send_frame(
    sock: socket.socket, payload: dict[str, Any], deadline: float | None = None
) -> None:
    data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(data) > _MAX_FRAME_BYTES:
        raise ModelHostError("too_large", "A model host message exceeded its size limit.")
    if deadline is not None:
        sock.settimeout(_remaining(deadline))
    try:
        sock.sendall(struct.pack(">I", len(data)) + data)
    except socket.timeout as exc:
        raise ModelHostError("timeout", "The model host did not answer in time.") from exc


def _valid_nonce(value: Any) -> bool:
    """Accept only the hex nonces that ``secrets.token_hex`` makes."""
    return (
        isinstance(value, str)
        and _NONCE_MIN_LENGTH <= len(value) <= _NONCE_MAX_LENGTH
        and all(character in _HEX_DIGITS for character in value)
    )


def _mac(token: bytes, role: str, server_nonce: str, client_nonce: str) -> str:
    if not (_valid_nonce(server_nonce) and _valid_nonce(client_nonce)):
        raise ModelHostError("protocol_mismatch", "A model host nonce is not valid.")
    message = f"{role}|{server_nonce}|{client_nonce}".encode("ascii")
    return hmac.new(token, message, hashlib.sha256).hexdigest()


# ---------------------------------------------------------------------------
# Host server
# ---------------------------------------------------------------------------
BackendFactory = Callable[[Any], Reranker]


def _default_backend(settings: Any) -> Reranker:
    return create_reranker(settings, in_process=True)


def _peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kibibytes.
    return int(peak if platform_paths.MACOS else peak * 1024)


class ModelHostServer:
    def __init__(
        self,
        paths: HostPaths,
        *,
        spec: dict[str, Any],
        fingerprint: str,
        idle_seconds: float,
        backend_factory: BackendFactory = _default_backend,
        transport: str = "auto",
    ) -> None:
        self.paths = paths
        self.spec = spec
        self.fingerprint = fingerprint
        self.idle_seconds = idle_seconds
        self.backend_factory = backend_factory
        self.transport = transport
        self.token = secrets.token_bytes(_TOKEN_BYTES)
        self.started = time.monotonic()
        self.last_activity = self.started
        self.active = 0
        self.requests = 0
        self.rejected = 0
        self.load_seconds: float | None = None
        self.load_error: str | None = None
        self._state_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._stop = threading.Event()
        self._backend: Reranker | None = None
        self._listener: socket.socket | None = None
        self._family = "unix"

    # -- lifecycle ---------------------------------------------------------
    def _backend_settings(self) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(**self.spec, model_host="off")

    def _warm(self) -> None:
        # The warm-up counts as an active request, so a short idle timeout
        # does not stop the host during a slow first model download.
        with self._state_lock:
            self.active += 1
        started = time.perf_counter()
        try:
            backend = self._get_backend()
            with self._model_lock:
                backend.score("warm-up", ["warm-up"])
        except Exception as exc:  # noqa: BLE001 - report and keep serving
            self.load_error = type(exc).__name__
            LOGGER.warning("Model warm-up failed with %s.", type(exc).__name__)
            return
        else:
            self.load_seconds = round(time.perf_counter() - started, 3)
            LOGGER.info("Model warm-up finished in %.3f s.", self.load_seconds)
        finally:
            with self._state_lock:
                self.active -= 1
                self.last_activity = time.monotonic()

    def _get_backend(self) -> Reranker:
        with self._state_lock:
            if self._backend is None:
                self._backend = self.backend_factory(self._backend_settings())
            return self._backend

    def _bind(self) -> socket.socket:
        use_unix = (
            self.transport != "tcp"
            and hasattr(socket, "AF_UNIX")
            and os.name != "nt"
            and len(os.fsencode(str(self.paths.socket))) <= _UNIX_PATH_LIMIT
        )
        if use_unix:
            try:
                self.paths.socket.unlink()
            except FileNotFoundError:
                pass
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            previous = os.umask(0o177)
            try:
                listener.bind(str(self.paths.socket))
            finally:
                os.umask(previous)
            self.paths.socket.chmod(0o600)
            self._family = "unix"
        else:
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listener.bind(("127.0.0.1", 0))
            self._family = "tcp"
        listener.listen(16)
        listener.settimeout(0.25)
        return listener

    def _endpoint_payload(self) -> dict[str, Any]:
        assert self._listener is not None
        address: Any
        if self._family == "unix":
            address = str(self.paths.socket)
        else:
            address = self._listener.getsockname()[1]
        return {
            "protocol": PROTOCOL_VERSION,
            "pid": os.getpid(),
            "fingerprint": self.fingerprint,
            "spec": self.spec,
            "family": self._family,
            "address": address,
            "idle_seconds": self.idle_seconds,
            "started_at": time.time(),
        }

    def serve(self) -> int:
        _ensure_private_directory(self.paths.root)
        lock_handle = self.paths.lock.open("a+b")
        try:
            deadline = time.monotonic() + _HOST_LOCK_WAIT_SECONDS
            while not _try_lock(lock_handle):
                if time.monotonic() >= deadline:
                    LOGGER.info("Another model host holds the lock. This host stops.")
                    return 3
                time.sleep(0.05)
            try:
                return self._serve_locked()
            finally:
                _remove_if_owned(self.paths, os.getpid())
                _unlock(lock_handle)
        finally:
            lock_handle.close()

    def _serve_locked(self) -> int:
        _write_private(self.paths.token, self.token.hex().encode("ascii"))
        self._listener = self._bind()
        _write_private(
            self.paths.endpoint,
            json.dumps(self._endpoint_payload(), sort_keys=True).encode("utf-8"),
        )
        LOGGER.info(
            "Model host %s started on %s transport.", os.getpid(), self._family
        )
        threading.Thread(target=self._warm, name="model-host-warm", daemon=True).start()
        next_check = time.monotonic() + _ENDPOINT_CHECK_SECONDS
        reason = "stop"
        try:
            while not self._stop.is_set():
                try:
                    connection, _ = self._listener.accept()
                except socket.timeout:
                    pass
                except OSError:
                    if self._stop.is_set():
                        break
                    raise
                else:
                    with self._state_lock:
                        self.active += 1
                        self.last_activity = time.monotonic()
                    threading.Thread(
                        target=self._handle,
                        args=(connection,),
                        name="model-host-connection",
                        daemon=True,
                    ).start()
                now = time.monotonic()
                with self._state_lock:
                    idle = self.active == 0 and now - self.last_activity >= self.idle_seconds
                if idle:
                    reason = "idle"
                    break
                if now >= next_check:
                    next_check = now + _ENDPOINT_CHECK_SECONDS
                    endpoint = _read_endpoint(self.paths)
                    if endpoint is None or endpoint.get("pid") != os.getpid():
                        # The state directory moved or another process took
                        # over the endpoint. This host has no clients left.
                        reason = "endpoint_lost"
                        break
        finally:
            self._listener.close()
        self._drain()
        LOGGER.info("Model host %s stopped: %s.", os.getpid(), reason)
        return 0

    def _drain(self) -> None:
        """Let open connections finish, for example the shutdown answer."""
        deadline = time.monotonic() + _DRAIN_SECONDS
        while time.monotonic() < deadline:
            with self._state_lock:
                if self.active <= 0:
                    return
            time.sleep(0.02)

    def request_stop(self, *_args: Any) -> None:
        self._stop.set()

    # -- connections -------------------------------------------------------
    def _handle(self, connection: socket.socket) -> None:
        try:
            connection.settimeout(_HOST_IO_TIMEOUT_SECONDS)
            if not self._authenticate(connection):
                return
            request = _recv_frame(connection, _MAX_FRAME_BYTES)
            response = self._dispatch(request)
            _send_frame(connection, response)
        except (ModelHostError, OSError) as exc:
            LOGGER.debug("Model host connection ended: %s.", type(exc).__name__)
        finally:
            try:
                connection.close()
            except OSError:
                pass
            with self._state_lock:
                self.active -= 1
                self.last_activity = time.monotonic()

    def _authenticate(self, connection: socket.socket) -> bool:
        server_nonce = secrets.token_hex(16)
        _send_frame(connection, {"protocol": PROTOCOL_VERSION, "nonce": server_nonce})
        hello = _recv_frame(connection, _MAX_HANDSHAKE_BYTES)
        client_nonce = hello.get("nonce")
        client_mac = hello.get("mac")
        valid = (
            _valid_nonce(client_nonce)
            and isinstance(client_mac, str)
            and client_mac.isascii()
            and hmac.compare_digest(
                client_mac,
                _mac(self.token, "client", server_nonce, client_nonce),
            )
        )
        if not valid:
            with self._state_lock:
                self.rejected += 1
            LOGGER.warning("Model host rejected a connection without a valid key.")
            return False
        _send_frame(
            connection,
            {
                "ok": True,
                "mac": _mac(self.token, "server", server_nonce, client_nonce),
                "fingerprint": self.fingerprint,
                "pid": os.getpid(),
            },
        )
        return True

    def _dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        with self._state_lock:
            self.requests += 1
        if op == "ping":
            return {"ok": True}
        if op == "status":
            return {"ok": True, "status": self.status()}
        if op == "shutdown":
            self._stop.set()
            return {"ok": True}
        if request.get("fingerprint") != self.fingerprint:
            return {"ok": False, "error": "fingerprint_mismatch"}
        if op == "score":
            return self._score(request)
        if op == "embed":
            return {"ok": False, "error": "unsupported", "message": "No embedding backend."}
        return {"ok": False, "error": "unknown_op"}

    def _score(self, request: dict[str, Any]) -> dict[str, Any]:
        query = request.get("query")
        documents = request.get("documents")
        if (
            not isinstance(query, str)
            or not isinstance(documents, list)
            or len(documents) > _MAX_DOCUMENTS
            or not all(isinstance(item, str) for item in documents)
        ):
            return {"ok": False, "error": "invalid_request"}
        started = time.perf_counter()
        try:
            backend = self._get_backend()
            with self._model_lock:
                scores = backend.score(query, documents)
        except (RerankerUnavailable, ImportError, OSError) as exc:
            # The message names the backend and model, never the query.
            return {"ok": False, "error": "unavailable", "message": str(exc)[:500]}
        except Exception as exc:  # noqa: BLE001 - never crash the host
            LOGGER.warning("Model backend failed with %s.", type(exc).__name__)
            return {"ok": False, "error": "backend_failed", "message": type(exc).__name__}
        LOGGER.debug(
            "Scored %d documents in %.1f ms.",
            len(documents),
            (time.perf_counter() - started) * 1000,
        )
        return {"ok": True, "scores": [float(value) for value in scores]}

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._state_lock:
            return {
                "pid": os.getpid(),
                "protocol": PROTOCOL_VERSION,
                "fingerprint": self.fingerprint,
                "spec": self.spec,
                "transport": self._family,
                "uptime_seconds": round(now - self.started, 3),
                "idle_seconds": self.idle_seconds,
                "idle_for_seconds": round(now - self.last_activity, 3),
                "active_connections": self.active,
                "requests": self.requests,
                "rejected_connections": self.rejected,
                "model_loaded": self.load_seconds is not None,
                "load_seconds": self.load_seconds,
                "load_error": self.load_error,
                "peak_rss_bytes": _peak_rss_bytes(),
            }


def serve_main(
    argv: list[str] | None = None,
    *,
    backend_factory: BackendFactory = _default_backend,
) -> int:
    parser = argparse.ArgumentParser(prog="ai-memory-model-host serve")
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--fingerprint", required=True)
    parser.add_argument("--idle-seconds", type=float, default=900.0)
    parser.add_argument("--transport", choices=("auto", "tcp"), default="auto")
    args = parser.parse_args(argv)
    paths = HostPaths.for_state_dir(args.state_dir)
    _ensure_private_directory(paths.root)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )
    server = ModelHostServer(
        paths,
        spec=json.loads(args.spec),
        fingerprint=args.fingerprint,
        idle_seconds=args.idle_seconds,
        backend_factory=backend_factory,
        transport=args.transport,
    )
    signal.signal(signal.SIGTERM, server.request_stop)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, server.request_stop)
    return server.serve()


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
_CHILDREN: list[subprocess.Popen[bytes]] = []
_CHILDREN_LOCK = threading.Lock()


def _reap_children() -> None:
    with _CHILDREN_LOCK:
        _CHILDREN[:] = [child for child in _CHILDREN if child.poll() is None]


def _connect(
    endpoint: dict[str, Any], token: bytes, deadline: float
) -> tuple[socket.socket, dict[str, Any]]:
    """Open an authenticated connection. Return the socket and the host hello."""
    family = endpoint.get("family")
    address = endpoint.get("address")
    if family == "unix" and isinstance(address, str) and hasattr(socket, "AF_UNIX"):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        target: Any = address
    elif family == "tcp" and isinstance(address, int) and 0 < address < 65536:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        target = ("127.0.0.1", address)
    else:
        raise ModelHostError("invalid_endpoint", "The model host endpoint is not valid.")
    try:
        sock.settimeout(min(_CONNECT_TIMEOUT_SECONDS, _remaining(deadline)))
        try:
            sock.connect(target)
        except socket.timeout as exc:
            raise ModelHostError("timeout", "The model host did not accept in time.") from exc
        handshake_deadline = min(deadline, time.monotonic() + _CONNECT_TIMEOUT_SECONDS)
        challenge = _recv_frame(sock, _MAX_HANDSHAKE_BYTES, handshake_deadline)
        server_nonce = challenge.get("nonce")
        if challenge.get("protocol") != PROTOCOL_VERSION or not _valid_nonce(server_nonce):
            raise ModelHostError("protocol_mismatch", "The model host protocol differs.")
        client_nonce = secrets.token_hex(16)
        _send_frame(
            sock,
            {
                "nonce": client_nonce,
                "mac": _mac(token, "client", server_nonce, client_nonce),
            },
            handshake_deadline,
        )
        hello = _recv_frame(sock, _MAX_HANDSHAKE_BYTES, handshake_deadline)
        host_mac = hello.get("mac")
        if not (
            hello.get("ok") is True
            and isinstance(host_mac, str)
            and host_mac.isascii()
            and hmac.compare_digest(
                host_mac, _mac(token, "server", server_nonce, client_nonce)
            )
        ):
            raise ModelHostError("auth_failed", "The model host did not prove its key.")
        return sock, hello
    except BaseException:
        sock.close()
        raise


class ModelHostClient:
    """Start, find, and call the model host of one state directory."""

    def __init__(
        self,
        settings: Any,
        *,
        command: Callable[[list[str]], list[str]] | None = None,
        transport: str = "auto",
    ) -> None:
        self.paths = HostPaths.for_state_dir(Path(settings.state_dir))
        self.spec = model_spec(settings)
        self.fingerprint = host_fingerprint(self.spec)
        self.idle_seconds = float(
            getattr(settings, "model_host_idle_seconds", constants.MODEL_HOST_IDLE_SECONDS)
        )
        self.timeout_seconds = float(
            getattr(
                settings,
                "model_host_timeout_seconds",
                constants.MODEL_HOST_TIMEOUT_SECONDS,
            )
        )
        self.command = command
        self.transport = transport
        self._cooldown_until = 0.0
        self._lock = threading.Lock()

    # -- public API --------------------------------------------------------
    def request(
        self,
        op: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        start: bool = True,
    ) -> dict[str, Any]:
        """Send one request to a host with this fingerprint. Start one if needed."""
        deadline = time.monotonic() + (
            self.timeout_seconds if timeout is None else timeout
        )
        with self._lock:
            if time.monotonic() < self._cooldown_until:
                raise ModelHostError(
                    "start_cooldown", "The model host failed to start a short time ago."
                )
        _reap_children()
        message = dict(payload or {})
        message["op"] = op
        message["fingerprint"] = self.fingerprint
        for attempt in range(2):
            sock = self._session(deadline, start=start)
            try:
                _send_frame(sock, message, deadline)
                response = _recv_frame(sock, _MAX_FRAME_BYTES, deadline)
            finally:
                sock.close()
            if response.get("ok") is True:
                return response
            error = str(response.get("error") or "error")
            if error == "fingerprint_mismatch" and attempt == 0:
                continue
            raise ModelHostError(error, str(response.get("message") or error))
        raise ModelHostError("fingerprint_mismatch", "The model host serves another model.")

    def status(self) -> dict[str, Any]:
        endpoint = _read_endpoint(self.paths)
        running = host_running(self.paths)
        result: dict[str, Any] = {
            "running": running,
            "state_dir": str(self.paths.root),
            "expected_fingerprint": self.fingerprint,
        }
        if not running or endpoint is None:
            return result
        result["fingerprint_matches"] = endpoint.get("fingerprint") == self.fingerprint
        try:
            sock, _ = _connect(endpoint, _read_token(self.paths), time.monotonic() + 5)
            try:
                deadline = time.monotonic() + 5
                _send_frame(sock, {"op": "status"}, deadline)
                response = _recv_frame(sock, _MAX_FRAME_BYTES, deadline)
            finally:
                sock.close()
            result["host"] = response.get("status")
        except (ModelHostError, OSError) as exc:
            result["error"] = getattr(exc, "code", type(exc).__name__)
            result["pid"] = endpoint.get("pid")
        return result

    def stop(self, wait_seconds: float = _STOP_WAIT_SECONDS) -> bool:
        """Stop the running host. Return True when no host runs afterwards.

        The whole stop, with the escalation to SIGTERM and SIGKILL, takes at
        most about ``wait_seconds``. Half of the time is for a graceful stop.
        """
        if not host_running(self.paths):
            self._cleanup_stale()
            return True
        endpoint = _read_endpoint(self.paths)
        started = time.monotonic()
        wait_seconds = max(0.0, wait_seconds)
        deadline = started + wait_seconds
        graceful_deadline = started + wait_seconds * 0.5
        terminate_deadline = started + wait_seconds * 0.8
        if endpoint is not None:
            try:
                sock, _ = _connect(endpoint, _read_token(self.paths), deadline)
                try:
                    _send_frame(sock, {"op": "shutdown"}, deadline)
                    _recv_frame(sock, _MAX_HANDSHAKE_BYTES, deadline)
                finally:
                    sock.close()
            except (ModelHostError, OSError):
                pass
        if self._wait_for_release(graceful_deadline):
            self._cleanup_stale()
            return True
        # The host did not answer. Terminate the process that holds the lock,
        # but only when the endpoint still names the same host: another client
        # can have replaced the host, and an old process ID can be reused.
        pid = self._signal_target(endpoint)
        if pid is not None:
            self._signal(pid, signal.SIGTERM)
            if not self._wait_for_release(terminate_deadline):
                if self._signal_target(endpoint) == pid:
                    self._signal(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        released = self._wait_for_release(deadline)
        if released:
            self._cleanup_stale()
        return released

    def _signal_target(self, original: dict[str, Any] | None) -> int | None:
        if original is None or not host_running(self.paths):
            return None
        current = _read_endpoint(self.paths)
        if current is None or current.get("pid") != original.get("pid"):
            return None
        pid = int(current["pid"])
        if pid <= 0 or pid == os.getpid() or not platform_paths.pid_is_running(pid):
            return None
        return pid

    @staticmethod
    def _signal(pid: int, signal_number: int) -> None:
        try:
            os.kill(pid, signal_number)
        except OSError:
            pass

    # -- internals ---------------------------------------------------------
    def _wait_for_release(self, deadline: float) -> bool:
        while host_running(self.paths):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        return True

    def _cleanup_stale(self) -> None:
        """Remove endpoint and socket files that no live host owns."""
        if host_running(self.paths):
            return
        for path in (self.paths.endpoint, self.paths.socket):
            try:
                path.unlink()
            except OSError:
                pass

    def _try_existing(self, deadline: float) -> socket.socket | None:
        endpoint = _read_endpoint(self.paths)
        if endpoint is None or endpoint.get("fingerprint") != self.fingerprint:
            return None
        try:
            sock, hello = _connect(endpoint, _read_token(self.paths), deadline)
        except (ModelHostError, OSError):
            return None
        if hello.get("fingerprint") != self.fingerprint:
            sock.close()
            return None
        return sock

    def _session(self, deadline: float, *, start: bool) -> socket.socket:
        sock = self._try_existing(deadline)
        if sock is not None:
            return sock
        if not start:
            raise ModelHostError("not_running", "The model host does not run.")
        # file_lock creates missing directories with the default mode.
        _ensure_private_directory(self.paths.root)
        try:
            with file_lock(self.paths.spawn_lock, _remaining(deadline)):
                return self._start_locked(deadline)
        except TimeoutError as exc:
            raise ModelHostError("timeout", "The model host start did not finish in time.") from exc

    def _start_locked(self, deadline: float) -> socket.socket:
        while True:
            # Another client can have started the host while this one waited.
            sock = self._try_existing(deadline)
            if sock is not None:
                return sock
            if not host_running(self.paths):
                break
            endpoint = _read_endpoint(self.paths)
            if endpoint is None:
                # A host that starts has not published its endpoint yet, and
                # a host that stops has removed it but holds the lock until
                # it exits. Look again until one of the two states changes.
                if time.monotonic() + 0.05 >= deadline:
                    raise ModelHostError("timeout", "The model host did not start in time.")
                time.sleep(0.05)
                continue
            # The host serves another model or does not answer. Replace it.
            LOGGER.info("Replacing model host %s.", endpoint.get("pid"))
            if not self.stop(wait_seconds=min(_STOP_WAIT_SECONDS, _remaining(deadline))):
                raise ModelHostError("stop_failed", "The old model host did not stop.")
            break
        self._cleanup_stale()
        process = self._spawn()
        try:
            return self._wait_for_host(deadline, process)
        except ModelHostError as exc:
            if exc.code != "timeout" or process.poll() is not None:
                with self._lock:
                    self._cooldown_until = (
                        time.monotonic() + _START_FAILURE_COOLDOWN_SECONDS
                    )
            raise

    def _wait_for_host(
        self, deadline: float, process: subprocess.Popen[bytes] | None
    ) -> socket.socket:
        while True:
            if process is not None and process.poll() is not None:
                raise ModelHostError(
                    "start_failed",
                    f"The model host stopped during start with exit code {process.returncode}.",
                )
            sock = self._try_existing(deadline)
            if sock is not None:
                return sock
            if time.monotonic() + 0.05 >= deadline:
                raise ModelHostError("timeout", "The model host did not start in time.")
            time.sleep(0.05)

    def _arguments(self) -> list[str]:
        return [
            "--state-dir",
            str(self.paths.root.parent),
            "--spec",
            json.dumps(self.spec, sort_keys=True, separators=(",", ":")),
            "--fingerprint",
            self.fingerprint,
            "--idle-seconds",
            repr(self.idle_seconds),
            "--transport",
            self.transport,
        ]

    def _spawn(self) -> subprocess.Popen[bytes]:
        _ensure_private_directory(self.paths.root)
        python, environment = platform_paths.subprocess_python()
        arguments = self._arguments()
        if self.command is not None:
            command = self.command(arguments)
        else:
            command = [python, "-m", "ai_memory_mcp.model_host", "serve", *arguments]
        try:
            if self.paths.log.stat().st_size > _LOG_ROTATE_BYTES:
                os.replace(self.paths.log, self.paths.log.with_name("host.previous.log"))
        except OSError:
            pass
        descriptor = os.open(self.paths.log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        options: dict[str, Any] = {}
        if os.name == "nt":
            options["creationflags"] = (
                subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
                | subprocess.DETACHED_PROCESS  # type: ignore[attr-defined]
            )
        else:
            # A new session keeps the host alive when the recall worker that
            # started it stops or receives a signal.
            options["start_new_session"] = True
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=descriptor,
                stderr=descriptor,
                cwd=str(self.paths.root),
                env=environment,
                close_fds=True,
                **options,
            )
        except OSError as exc:
            with self._lock:
                self._cooldown_until = time.monotonic() + _START_FAILURE_COOLDOWN_SECONDS
            raise ModelHostError("start_failed", "The model host could not start.") from exc
        finally:
            os.close(descriptor)
        with _CHILDREN_LOCK:
            _CHILDREN.append(process)
        return process


class HostedReranker:
    """A Reranker that scores in the shared model host."""

    def __init__(self, settings: Any, *, client: ModelHostClient | None = None) -> None:
        self.name = (getattr(settings, "reranker", "none") or "none").strip().casefold()
        self.model_name = (getattr(settings, "reranker_model", "") or "").strip()
        self.max_length = constants.RERANK_MODEL_MAX_TOKENS
        self.client = client or ModelHostClient(settings)

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        try:
            response = self.client.request(
                "score", {"query": query, "documents": list(documents)}
            )
            scores = response.get("scores")
            if not isinstance(scores, list) or len(scores) != len(documents):
                raise ModelHostError("invalid", "The model host returned wrong scores.")
            return [float(value) for value in scores]
        except ModelHostError as exc:
            if exc.code == "unavailable":
                raise RerankerUnavailable(str(exc)) from exc
            raise RerankerUnavailable(
                f"The model host is not available ({exc.code})."
            ) from exc
        except (OSError, ValueError, TypeError) as exc:
            raise RerankerUnavailable(
                f"The model host is not available ({type(exc).__name__})."
            ) from exc


_HOSTED: dict[tuple[str, str], HostedReranker] = {}
_HOSTED_LOCK = threading.Lock()


def hosted_reranker(settings: Any) -> HostedReranker:
    """Return one HostedReranker for each state directory and fingerprint."""
    client = ModelHostClient(settings)
    key = (str(client.paths.root), client.fingerprint)
    with _HOSTED_LOCK:
        reranker = _HOSTED.get(key)
        if reranker is None:
            reranker = HostedReranker(settings, client=client)
            _HOSTED[key] = reranker
        else:
            # Timeouts can change without a change of the model.
            reranker.client.timeout_seconds = client.timeout_seconds
            reranker.client.idle_seconds = client.idle_seconds
        return reranker


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["serve"]:
        return serve_main(arguments[1:])
    parser = argparse.ArgumentParser(
        prog="ai-memory-model-host",
        description=(
            "Show or stop the shared local model host. "
            "The first recall that needs a model starts the host."
        ),
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("status", help="Show the state of the model host as JSON.")
    subcommands.add_parser("stop", help="Stop the model host.")
    args = parser.parse_args(arguments)
    from .config import Settings

    client = ModelHostClient(Settings.from_env())
    if args.command == "status":
        print(json.dumps(client.status(), indent=2, sort_keys=True))
        return 0
    stopped = client.stop()
    print(json.dumps({"stopped": stopped}, sort_keys=True))
    return 0 if stopped else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
