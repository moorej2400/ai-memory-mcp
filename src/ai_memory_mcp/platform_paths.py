"""Resolve interpreter, executable, and per-user directories for each host OS.

Every platform-conditional path in this project funnels through this module so
that Windows, macOS, and Linux differences live in exactly one place instead of
being rediscovered at each call site.
"""

from __future__ import annotations

import errno
import os
import shutil
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import quote

WINDOWS = os.name == "nt"
MACOS = sys.platform == "darwin"

# Console scripts carry an extension only on Windows.
EXECUTABLE_SUFFIX = ".exe" if WINDOWS else ""


def venv_bin_dir(venv_root: Path) -> Path:
    """Return the directory holding one environment's console scripts."""
    return venv_root / ("Scripts" if WINDOWS else "bin")


def venv_python(venv_root: Path) -> Path:
    """Return the interpreter of one environment.

    POSIX environments always provide ``python3``; the unsuffixed ``python``
    symlink is conventional but omitted by some distribution builds, so it is
    only used when it actually exists.
    """
    bin_dir = venv_bin_dir(venv_root)
    if WINDOWS:
        return bin_dir / "python.exe"
    interpreter = bin_dir / "python"
    return interpreter if interpreter.exists() else bin_dir / "python3"


def venv_executable(venv_root: Path, name: str) -> Path:
    """Return one console script of an environment with the platform suffix."""
    return venv_bin_dir(venv_root) / f"{name}{EXECUTABLE_SUFFIX}"


def venv_site_packages(venv_root: Path) -> list[Path]:
    """Return every ``site-packages`` directory of one environment.

    Windows uses a single version-independent ``Lib`` directory. POSIX nests
    ``site-packages`` under a version-specific directory, so the layout is
    discovered rather than assumed.
    """
    if WINDOWS:
        return [venv_root / "Lib" / "site-packages"]
    return sorted((venv_root / "lib").glob("python*/site-packages"))


def subprocess_python(
    environment: Mapping[str, str] | None = None,
) -> tuple[str, dict[str, str] | None]:
    """Return a Python command whose PID belongs to the supervised interpreter.

    Some Windows venv launchers create a second interpreter process. The
    launcher PID cannot identify worker leases or reliably stop that child.
    """
    inherited = dict(os.environ if environment is None else environment)
    if not WINDOWS or sys.prefix == sys.base_prefix:
        return sys.executable, inherited if environment is not None else None

    base_executable = getattr(sys, "_base_executable", None)
    site_packages = venv_site_packages(Path(sys.prefix))
    if (
        not base_executable
        or not Path(base_executable).is_file()
        or not site_packages
    ):
        return sys.executable, inherited if environment is not None else None

    # The base interpreter does not read the venv configuration, so expose the
    # editable source and venv dependencies explicitly before ambient paths.
    paths = [
        str(Path(__file__).resolve().parents[1]),
        *(str(path) for path in site_packages),
        inherited.get("PYTHONPATH", ""),
    ]
    inherited["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
    inherited["PYTHONNOUSERSITE"] = "1"
    inherited["VIRTUAL_ENV"] = str(Path(sys.prefix))
    inherited.pop("PYTHONHOME", None)
    return str(base_executable), inherited


def user_app_data_dir() -> Path:
    """Return the per-user application data directory of the host platform.

    Claude Desktop and VS Code both store per-user configuration beneath this
    directory using the same relative layout on every OS, so callers only need
    to vary the root.
    """
    home = Path.home()
    if WINDOWS:
        configured = os.environ.get("APPDATA")
        return Path(configured) if configured else home / "AppData" / "Roaming"
    if MACOS:
        return home / "Library" / "Application Support"
    configured = os.environ.get("XDG_CONFIG_HOME")
    return Path(configured) if configured else home / ".config"


def path_key(path: Path) -> str:
    """Return a key that is equal for two paths naming the same directory.

    For a path that exists the key is the filesystem's own identity for it
    (device plus inode). That is authoritative regardless of platform, which
    matters because case sensitivity is a property of the volume rather than
    the operating system: macOS can be formatted case-sensitive, and an
    external volume mounted on Linux can be case-insensitive.

    A path that does not exist yet has no identity to read, so it falls back to
    the host's usual convention.
    """
    resolved = path.resolve()
    try:
        status = resolved.stat()
    except OSError:
        text = str(resolved)
        return text.casefold() if (WINDOWS or MACOS) else text
    return f"id:{status.st_dev}:{status.st_ino}"


# GetExitCodeProcess reports this value while the process still runs.
_WINDOWS_STILL_ACTIVE = 259
# PROCESS_QUERY_LIMITED_INFORMATION is enough to read an exit code.
_WINDOWS_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


# OpenProcess fails with this error for a live process of another user.
_WINDOWS_ERROR_ACCESS_DENIED = 5


def _kernel32() -> object:
    import ctypes

    # use_last_error lets ctypes.get_last_error() read the OpenProcess error.
    return ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]


def _windows_last_error() -> int:
    import ctypes

    reader = getattr(ctypes, "get_last_error", None)
    return int(reader()) if reader is not None else 0


def pid_is_running(pid: int) -> bool:
    """Return whether one process ID belongs to a live process.

    On Windows, ``os.kill(pid, 0)`` calls ``TerminateProcess`` and stops the
    target, so liveness uses ``OpenProcess`` and ``GetExitCodeProcess``.
    """
    if not isinstance(pid, int) or pid <= 0:
        return False
    if WINDOWS:
        import ctypes

        kernel32 = _kernel32()
        handle = kernel32.OpenProcess(  # type: ignore[attr-defined]
            _WINDOWS_PROCESS_QUERY_LIMITED_INFORMATION,
            False,
            pid,
        )
        if not handle:
            # Access denied proves that the process exists, as a POSIX
            # PermissionError does. Any other error means no such process.
            return _windows_last_error() == _WINDOWS_ERROR_ACCESS_DENIED
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(  # type: ignore[attr-defined]
                handle,
                ctypes.byref(code),
            ):
                return False
            return code.value == _WINDOWS_STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)  # type: ignore[attr-defined]
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def trash_directory() -> Path | None:
    """Return the per-user trash directory, or None when none is safe to use.

    Windows has no Recycle Bin path that this project can use without a new
    dependency, so callers must ask for a permanent deletion there.
    """
    if WINDOWS:
        return None
    home = Path.home()
    if MACOS:
        return home / ".Trash"
    configured = os.environ.get("XDG_DATA_HOME")
    return (Path(configured) if configured else home / ".local" / "share") / "Trash"


def _unique_child(directory: Path, name: str) -> Path:
    candidate = directory / name
    if not candidate.exists() and not candidate.is_symlink():
        return candidate
    stem, dot, suffix = name.partition(".")
    stamp = time.strftime("%Y%m%dT%H%M%S")
    for number in range(1, 10_000):
        label = f"{stem} {stamp}-{number}"
        candidate = directory / (f"{label}.{suffix}" if dot else label)
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
    raise FileExistsError(f"No free trash name for {name}.")


def _move(source: Path, destination: Path) -> None:
    try:
        os.rename(source, destination)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        # A different volume needs a copy. shutil.move removes the source
        # only after the copy completes.
        shutil.move(str(source), str(destination))


def move_to_trash(path: Path, *, trash_root: Path | None = None) -> Path:
    """Move one file or directory to the user trash and return its new path.

    macOS uses ``~/.Trash`` with a unique name. Other POSIX systems use the
    XDG trash layout with a ``.trashinfo`` record, so a file manager can
    restore the item to its original location.
    """
    root = trash_root if trash_root is not None else trash_directory()
    if root is None:
        raise OSError("This platform has no supported trash directory.")
    source = path.absolute()
    if MACOS:
        root.mkdir(parents=True, exist_ok=True)
        destination = _unique_child(root, source.name)
        _move(source, destination)
        return destination
    files = root / "files"
    info = root / "info"
    files.mkdir(parents=True, exist_ok=True)
    info.mkdir(parents=True, exist_ok=True)
    for _attempt in range(100):
        destination = _unique_child(files, source.name)
        info_path = info / f"{destination.name}.trashinfo"
        try:
            # The specification reserves a trash name with the info file.
            descriptor = os.open(
                info_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
        except FileExistsError:
            continue
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(
                "[Trash Info]\n"
                f"Path={quote(str(source))}\n"
                f"DeletionDate={time.strftime('%Y-%m-%dT%H:%M:%S')}\n"
            )
        try:
            _move(source, destination)
        except BaseException:
            info_path.unlink(missing_ok=True)
            raise
        return destination
    raise FileExistsError(f"No free trash name for {source.name}.")
