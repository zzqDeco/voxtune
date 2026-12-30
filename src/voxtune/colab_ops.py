# SPDX-License-Identifier: Apache-2.0
"""Standalone host-side Colab queue, deployment, keepalive, and artifact mirror CLI."""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

DEFAULT_REMOTE_REPO_DIR = "/content/voxtune"
DEFAULT_REMOTE_SRC_TAR = "content/voxtune-src.tar.gz"
DEFAULT_REMOTE_DONE_FLAG = "/content/ALL_DONE_VOXTUNE_V1"


def resolve_run_tag_paths(run_tag: str = "v1") -> dict[str, str]:
    """Return isolated remote workspace, Drive, log, pid, and done-flag paths for `run_tag`."""
    raw = (run_tag or "v1").strip() or "v1"
    if raw == "v1":
        return {
            "run_tag": "v1",
            "corpus_dir": "/content/voxtune_corpus",
            "run_dir": "/content/voxtune_runs/v1",
            "drive_root": "/content/drive/MyDrive/VoxTune/v1",
            "done_flag": DEFAULT_REMOTE_DONE_FLAG,
            "log_path": "/content/voxtune_v1.log",
            "offset_path": "/content/voxtune_v1.offset",
            "pid_path": "/content/voxtune_v1.pid",
            "drive_log_path": "/content/drive/MyDrive/VoxTune/v1/logs/voxtune_v1.log",
        }
    safe = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in raw)
    return {
        "run_tag": safe,
        "corpus_dir": f"/content/voxtune_corpus_{safe}",
        "run_dir": f"/content/voxtune_runs/{safe}",
        "drive_root": f"/content/drive/MyDrive/VoxTune/{safe}",
        "done_flag": f"/content/ALL_DONE_VOXTUNE_{safe.upper()}",
        "log_path": f"/content/voxtune_{safe}.log",
        "offset_path": f"/content/voxtune_{safe}.offset",
        "pid_path": f"/content/voxtune_{safe}.pid",
        "drive_log_path": f"/content/drive/MyDrive/VoxTune/{safe}/logs/voxtune_{safe}.log",
    }

_PACK_INCLUDE_FILES: tuple[str, ...] = ("pyproject.toml", "README.md", "WEIGHTS_LICENSE.md")
_PACK_INCLUDE_DIRS: tuple[str, ...] = ("configs", "src", "scripts", "tests")
_EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".git",
        ".runtime",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
    }
)


def resolve_colab_bin(colab_bin: str | None = None) -> str:
    if colab_bin:
        return colab_bin
    env_bin = os.environ.get("COLAB_BIN")
    if env_bin:
        return env_bin
    found = shutil.which("colab")
    if found:
        return found
    return str(Path.home() / ".local" / "bin" / "colab")


def _default_repo_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def _make_logger(log_path: Path | None) -> Callable[[str], None]:
    def _emit(msg: str) -> None:
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}\n"
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        sys.stdout.write(line)
        sys.stdout.flush()

    return _emit


def _should_exclude(rel: Path) -> bool:
    for part in rel.parts:
        if part in _EXCLUDED_DIR_NAMES or part.startswith("._"):
            return True
    return rel.suffix in {".pyc", ".pyo"}


def pack_source_archive(repo_dir: Path, out_tar_gz: Path) -> dict[str, Any]:
    """Create a deterministic gzip tarball of the VoxTune source tree."""
    root = repo_dir.resolve()
    files: list[Path] = []
    for fname in _PACK_INCLUDE_FILES:
        fp = root / fname
        if fp.is_file():
            files.append(fp)
    for dname in _PACK_INCLUDE_DIRS:
        dp = root / dname
        if not dp.is_dir():
            continue
        for item in sorted(dp.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(root)
            if _should_exclude(rel):
                continue
            files.append(item)

    files.sort(key=lambda p: p.relative_to(root).as_posix())
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_tar_gz.with_suffix(out_tar_gz.suffix + ".tmp")

    with tmp_path.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            with tarfile.open(fileobj=gz_fh, mode="w") as tf:
                for fp in files:
                    rel_posix = fp.relative_to(root).as_posix()
                    info = tf.gettarinfo(str(fp), arcname=rel_posix)
                    info.mtime = 0
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    info.mode = 0o755 if (info.mode & 0o111) else 0o644
                    with fp.open("rb") as src_fh:
                        tf.addfile(info, src_fh)

    tmp_path.replace(out_tar_gz)
    sha256 = hashlib.sha256(out_tar_gz.read_bytes()).hexdigest()
    return {
        "path": out_tar_gz,
        "size_bytes": out_tar_gz.stat().st_size,
        "sha256": sha256,
        "file_count": len(files),
    }


def _kill_proc_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def _is_local_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _retire_local_watcher_pid(pid: int, logger: Callable[[str], None]) -> None:
    """Politely terminate an idle post-completion standby watcher and its child processes."""
    if not _is_local_pid_alive(pid):
        return
    logger(f"[handoff] retiring completed upstream watcher pid={pid} and children...")
    subprocess.run(["pkill", "-TERM", "-P", str(pid)], capture_output=True, check=False)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    for _ in range(10):
        if not _is_local_pid_alive(pid):
            logger(f"[handoff] upstream watcher pid={pid} exited cleanly.")
            return
        time.sleep(0.5)
    subprocess.run(["pkill", "-KILL", "-P", str(pid)], capture_output=True, check=False)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    logger(f"[handoff] forced termination of upstream watcher pid={pid}.")


def _build_remote_worker_call(argv: list[str], remote_repo_dir: str) -> str:
    return (
        "import importlib, sys\n"
        f"src_dir = {f'{remote_repo_dir}/src'!r}\n"
        "if src_dir not in sys.path:\n"
        "    sys.path.insert(0, src_dir)\n"
        "import voxtune.remote_worker as _rw\n"
        "importlib.reload(_rw)\n"
        f"_rw.main({argv!r})\n"
    )


def colab_upload_file(
    colab_bin: str,
    session: str,
    local_src: Path,
    remote_rel: str,
    *,
    timeout: int = 300,
    logger: Callable[[str], None] = print,
) -> bool:
    if not local_src.is_file():
        return False
    for attempt in range(1, 4):
        try:
            res = subprocess.run(
                [colab_bin, "upload", "-s", session, str(local_src), remote_rel],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if res.returncode == 0:
                return True
            logger(f"[upload] try {attempt} failed for {remote_rel}: {(res.stderr or res.stdout).strip()[:160]}")
        except Exception as exc:
            logger(f"[upload] try {attempt} exc for {remote_rel}: {exc}")
        time.sleep(4 * attempt)
    return False


def colab_download_file(
    colab_bin: str,
    session: str,
    remote_rel: str,
    local_dst: Path,
    *,
    timeout: int = 180,
) -> bool:
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = local_dst.with_suffix(local_dst.suffix + ".tmp")
    tmp_p.unlink(missing_ok=True)
    try:
        res = subprocess.run(
            [colab_bin, "download", "-s", session, remote_rel, str(tmp_p)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if res.returncode == 0 and tmp_p.is_file() and tmp_p.stat().st_size > 16:
            tmp_p.replace(local_dst)
            return True
    except Exception:
        pass
    tmp_p.unlink(missing_ok=True)
    return False


def _verify_session_alive(colab_bin: str, session: str) -> bool:
    try:
        res = subprocess.run(
            [colab_bin, "sessions"],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        out = (res.stdout or "") + "\n" + (res.stderr or "")
        return f"[{session}]" in out
    except Exception:
        return False


def _check_remote_flag_exists(colab_bin: str, session: str, remote_flag: str) -> bool:
    snippet = f"from pathlib import Path\nprint('FLAG_EXISTS=' + str(Path({remote_flag!r}).is_file()), flush=True)\n"
    try:
        res = subprocess.run(
            [colab_bin, "exec", "--timeout", "45", "-s", session],
            input=snippet,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return "FLAG_EXISTS=True" in (res.stdout or "")
    except Exception:
        return False


def wait_for_local_files(
    wait_files: list[Path],
    *,
    wait_log_file: Path | None = None,
    wait_log_markers: list[str] | None = None,
    poll_sec: float = 30.0,
    min_bytes: int = 50,
    upstream_pid: int | None = None,
    colab_bin: str | None = None,
    session: str | None = None,
    fallback_remote_done_flag: str | None = None,
    logger: Callable[[str], None] = print,
    sleep_fn: Callable[[float], None] = time.sleep,
    pid_alive_fn: Callable[[int], bool] = _is_local_pid_alive,
    session_alive_fn: Callable[[str, str], bool] = _verify_session_alive,
    remote_flag_fn: Callable[[str, str, str], bool] = _check_remote_flag_exists,
    max_polls: int | None = None,
) -> bool:
    """Passively wait on local files and/or log markers with ZERO `colab` CLI calls."""
    markers = [m for m in (wait_log_markers or []) if m]
    if not wait_files and not (wait_log_file is not None and markers):
        return True

    poll_idx = 0
    while True:
        poll_idx += 1
        files_ok = all(p.is_file() and p.stat().st_size > min_bytes for p in wait_files)
        markers_ok = True
        missing_markers: list[str] = []
        if wait_log_file is not None and markers:
            if wait_log_file.is_file():
                try:
                    txt = wait_log_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    txt = ""
                missing_markers = [m for m in markers if m not in txt]
                markers_ok = len(missing_markers) == 0
            else:
                missing_markers = list(markers)
                markers_ok = False

        if files_ok and markers_ok:
            logger(
                f"[queue] upstream trigger satisfied (files={len(wait_files)}, "
                f"log_markers={len(markers)})!"
            )
            return True

        if upstream_pid is not None and not pid_alive_fn(upstream_pid):
            logger(f"[queue] upstream pid={upstream_pid} exited before trigger satisfied.")
            if colab_bin and session:
                if not session_alive_fn(colab_bin, session):
                    logger(f"[queue] session '{session}' is gone; aborting handoff cleanly.")
                    return False
                if fallback_remote_done_flag and remote_flag_fn(colab_bin, session, fallback_remote_done_flag):
                    logger(f"[queue] remote fallback flag {fallback_remote_done_flag} found; proceeding!")
                    return True
            return False

        if poll_idx == 1 or poll_idx % 20 == 0:
            missing_files = [
                p.name for p in wait_files if not (p.is_file() and p.stat().st_size > min_bytes)
            ]
            logger(
                f"[queue] passive wait poll={poll_idx} (zero colab calls); "
                f"upstream_pid={upstream_pid} waiting_files={missing_files} "
                f"waiting_markers={missing_markers}"
            )

        if max_polls is not None and poll_idx >= max_polls:
            return False
        sleep_fn(poll_sec)


def retire_remote_pid_and_cleanup(
    colab_bin: str,
    session: str,
    *,
    remote_pid_file: str | None = None,
    cleanup_remote_paths: list[str] | None = None,
    logger: Callable[[str], None] = print,
) -> bool:
    """Stop a remote detached process group via its PID file and remove specified paths."""
    clean_paths = [p for p in (cleanup_remote_paths or []) if p]
    if not remote_pid_file and not clean_paths:
        return True
    snippet = (
        "import os, shutil, signal, time\n"
        "from pathlib import Path\n"
        f"pid_file = {remote_pid_file!r}\n"
        "if pid_file:\n"
        "    pf = Path(pid_file)\n"
        "    if pf.is_file():\n"
        "        try:\n"
        "            pid = int(pf.read_text(encoding='utf-8').strip())\n"
        "        except Exception:\n"
        "            pid = -1\n"
        "        if pid > 0:\n"
        "            for sig in (signal.SIGTERM, signal.SIGKILL):\n"
        "                try:\n"
        "                    os.killpg(pid, sig)\n"
        "                except Exception:\n"
        "                    try:\n"
        "                        os.kill(pid, sig)\n"
        "                    except Exception:\n"
        "                        pass\n"
        "                deadline = time.monotonic() + (5.0 if sig == signal.SIGTERM else 2.0)\n"
        "                alive = True\n"
        "                while time.monotonic() < deadline:\n"
        "                    try:\n"
        "                        os.kill(pid, 0)\n"
        "                        time.sleep(0.25)\n"
        "                    except OSError:\n"
        "                        alive = False\n"
        "                        break\n"
        "                if not alive:\n"
        "                    break\n"
        "        pf.unlink(missing_ok=True)\n"
        "        print(f'RETIRED_REMOTE_PID pid={pid}', flush=True)\n"
        f"for raw_p in {clean_paths!r}:\n"
        "    p = Path(raw_p)\n"
        "    if p.is_dir():\n"
        "        shutil.rmtree(p, ignore_errors=True)\n"
        "        print(f'CLEANED_DIR {p}', flush=True)\n"
        "    elif p.exists():\n"
        "        p.unlink(missing_ok=True)\n"
        "        print(f'CLEANED_FILE {p}', flush=True)\n"
        "print('REMOTE_RETIRE_OK', flush=True)\n"
    )
    res = subprocess.run(
        [colab_bin, "exec", "--timeout", "60", "-s", session],
        input=snippet,
        capture_output=True,
        text=True,
        check=False,
    )
    out = ((res.stdout or "") + (res.stderr or "")).strip()
    logger(f"[handoff] remote retire rc={res.returncode}: {out[-240:]}")
    return res.returncode == 0 and "REMOTE_RETIRE_OK" in out


def parse_download_specs(specs: list[str] | None) -> list[tuple[str, Path]]:
    pairs: list[tuple[str, Path]] = []
    for raw in specs or []:
        if ":" not in raw:
            raise ValueError(f"Expected '<remote_rel>:<local_abs>', got {raw!r}")
        remote_rel, local_abs = raw.split(":", 1)
        pairs.append((remote_rel.strip(), Path(local_abs.strip())))
    return pairs


def parse_env_pairs(pairs: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in pairs or []:
        if "=" not in raw:
            raise ValueError(f"Expected 'KEY=VALUE', got {raw!r}")
        k, v = raw.split("=", 1)
        out[k.strip()] = v
    return out


def parse_post_complete_argv(raw_json: str | None) -> list[str] | None:
    if not raw_json:
        return None
    parsed = json.loads(raw_json)
    if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed) or not parsed:
        raise ValueError("--post-complete-exec-json must be a non-empty JSON list of strings")
    return list(parsed)


def run_pre_handoff_downloads(
    colab_bin: str,
    session: str,
    pairs: list[tuple[str, Path]],
    logger: Callable[[str], None] = print,
) -> list[str]:
    pulled: list[str] = []
    for remote_rel, local_dst in pairs:
        if colab_download_file(colab_bin, session, remote_rel, local_dst, timeout=240):
            sz = local_dst.stat().st_size
            sz_lbl = f"{sz // 1048576}MB" if sz >= 1048576 else f"{sz // 1024}KB"
            pulled.append(f"{local_dst.name}({sz_lbl})")
            logger(f"[handoff] pre-downloaded {remote_rel} -> {local_dst} ({sz_lbl})")
        else:
            logger(f"[handoff] WARNING: pre-download failed for {remote_rel}")
    return pulled


def sync_code_to_remote(
    colab_bin: str,
    session: str,
    repo_dir: Path,
    *,
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR,
    logger: Callable[[str], None] = print,
) -> bool:
    with tempfile.TemporaryDirectory(prefix="voxtune_pack_") as tmp_dir:
        tar_path = Path(tmp_dir) / "voxtune-src.tar.gz"
        meta = pack_source_archive(repo_dir, tar_path)
        logger(
            f"[sync-code] packed {meta['file_count']} files "
            f"({meta['size_bytes'] // 1024} KiB, sha256={meta['sha256'][:12]})"
        )
        if not colab_upload_file(
            colab_bin, session, tar_path, DEFAULT_REMOTE_SRC_TAR, timeout=180, logger=logger
        ):
            return False

    extract_snippet = (
        "import sys, tarfile\n"
        "from pathlib import Path\n"
        f"dst = Path({remote_repo_dir!r})\n"
        "dst.mkdir(parents=True, exist_ok=True)\n"
        f"with tarfile.open('/{DEFAULT_REMOTE_SRC_TAR}', 'r:gz') as tf:\n"
        "    if sys.version_info >= (3, 12):\n"
        "        tf.extractall(dst, filter='data')\n"
        "    else:\n"
        "        tf.extractall(dst)\n"
        "print(f'SYNC_CODE_OK {dst}', flush=True)\n"
    )
    res = subprocess.run(
        [colab_bin, "exec", "--timeout", "120", "-s", session],
        input=extract_snippet,
        capture_output=True,
        text=True,
        check=False,
    )
    out = ((res.stdout or "") + (res.stderr or "")).strip()
    if res.returncode != 0 or "SYNC_CODE_OK" not in out:
        logger(f"[sync-code] remote extract FAILED: {out[-240:]}")
        return False
    logger(f"[sync-code] remote ready at {remote_repo_dir}")
    return True


def deploy_pipeline(
    colab_bin: str,
    session: str,
    repo_dir: Path,
    *,
    config_rel: str = "configs/voxtune_v1_a100.yaml",
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR,
    run_tag: str = "v1",
    multitrack_pt_dirs: list[str] | None = None,
    multitrack_val_pt: str = "/content/corpus_v3/val_gold_musdb18hq.pt",
    logger: Callable[[str], None] = print,
) -> bool:
    if not sync_code_to_remote(colab_bin, session, repo_dir, remote_repo_dir=remote_repo_dir, logger=logger):
        return False

    paths = resolve_run_tag_paths(run_tag)
    argv = [
        "launch",
        "--repo-dir",
        remote_repo_dir,
        "--config",
        config_rel,
        "--log-path",
        paths["log_path"],
        "--offset-path",
        paths["offset_path"],
        "--pid-path",
        paths["pid_path"],
        "--done-flag",
        paths["done_flag"],
        "--corpus-dir",
        paths["corpus_dir"],
        "--run-dir",
        paths["run_dir"],
        "--drive-root",
        paths["drive_root"],
    ]
    for d in (multitrack_pt_dirs or ["/content/corpus_v3/shards"]):
        argv.extend(["--multitrack-pt-dir", d])
    if multitrack_val_pt:
        argv.extend(["--multitrack-val-pt", multitrack_val_pt])

    snippet = _build_remote_worker_call(argv, remote_repo_dir)
    res = subprocess.run(
        [colab_bin, "exec", "--timeout", "240", "-s", session],
        input=snippet,
        capture_output=True,
        text=True,
        check=False,
    )
    out = ((res.stdout or "") + (res.stderr or "")).strip()
    logger(f"[deploy:{paths['run_tag']}] rc={res.returncode} {out[-240:]}")
    return res.returncode == 0


def build_mirror_plan(
    mirror_dir: Path,
    *,
    include_final: bool,
    run_tag: str = "v1",
) -> list[tuple[list[str], Path]]:
    paths = resolve_run_tag_paths(run_tag)
    r_run = paths["run_dir"].lstrip("/")
    r_drv = paths["drive_root"].lstrip("/")
    targets: list[tuple[list[str], Path]] = [
        (
            [f"{r_run}/latest.pt", f"{r_drv}/checkpoints/latest.pt"],
            mirror_dir / "latest.pt",
        ),
        (
            [f"{r_run}/best.pt", f"{r_drv}/best.pt"],
            mirror_dir / "best.pt",
        ),
        (
            [f"{r_run}/best_stage1.pt", f"{r_drv}/best_stage1.pt"],
            mirror_dir / "best_stage1.pt",
        ),
        (
            [f"{r_run}/train_summary.json", f"{r_drv}/train_summary.json"],
            mirror_dir / "train_summary.json",
        ),
    ]
    if include_final:
        targets.extend(
            [
                (
                    [f"{r_run}/zero_sim_report.json", f"{r_drv}/zero_sim_report.json"],
                    mirror_dir / "zero_sim_report.json",
                ),
                (
                    [f"{r_run}/zero_sim_report.md", f"{r_drv}/zero_sim_report.md"],
                    mirror_dir / "zero_sim_report.md",
                ),
                (
                    [f"{r_run}/export/model.onnx", f"{r_drv}/export/model.onnx"],
                    mirror_dir / "model.onnx",
                ),
                (
                    [f"{r_run}/export/voxtune_config.json", f"{r_drv}/export/voxtune_config.json"],
                    mirror_dir / "voxtune_config.json",
                ),
                (
                    [f"{r_run}/export/export_manifest.json", f"{r_drv}/export/export_manifest.json"],
                    mirror_dir / "export_manifest.json",
                ),
            ]
        )
    return targets


def mirror_artifacts(
    colab_bin: str,
    session: str,
    mirror_dir: Path,
    *,
    include_final: bool,
    run_tag: str = "v1",
    logger: Callable[[str], None] = print,
) -> list[str]:
    pulled: list[str] = []
    for remote_cands, local_dst in build_mirror_plan(
        mirror_dir, include_final=include_final, run_tag=run_tag
    ):
        for rcand in remote_cands:
            if colab_download_file(colab_bin, session, rcand, local_dst):
                sz = local_dst.stat().st_size
                sz_lbl = f"{sz // 1048576}MB" if sz >= 1048576 else f"{sz // 1024}KB"
                pulled.append(f"{local_dst.name}({sz_lbl})")
                break
    if pulled:
        logger(f"[mirror] synced locally: {', '.join(pulled)}")
    return pulled


def _run_probe_cycle(
    colab_bin: str,
    session: str,
    cycle: int,
    *,
    remote_repo_dir: str,
    run_tag: str = "v1",
    ticks: int,
    interval_sec: int,
    logger: Callable[[str], None],
) -> tuple[bool, bool, bool, int]:
    paths = resolve_run_tag_paths(run_tag)
    logger(f"--- voxtune[{paths['run_tag']}] probe cycle {cycle} ---")
    snippet = _build_remote_worker_call(
        [
            "probe",
            "--log-path",
            paths["log_path"],
            "--offset-path",
            paths["offset_path"],
            "--pid-path",
            paths["pid_path"],
            "--done-flag",
            paths["done_flag"],
            "--drive-log-path",
            paths["drive_log_path"],
            "--ticks",
            str(ticks),
            "--interval-sec",
            str(interval_sec),
        ],
        remote_repo_dir,
    )
    proc = subprocess.Popen(
        [colab_bin, "exec", "--timeout", "120", "-s", session],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        proc.stdin.write(snippet)
        proc.stdin.close()
    except BrokenPipeError:
        pass

    line_q: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        try:
            for raw in proc.stdout:
                line_q.put(raw.rstrip("\n"))
        finally:
            line_q.put(None)

    threading.Thread(target=_reader, daemon=True).start()
    saw_done = False
    need_launch = False
    session_gone = False
    deadline = time.monotonic() + max(120.0, float(ticks * interval_sec) + 50.0)
    silence_limit = max(90.0, float(interval_sec) * 4.4)

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _kill_proc_group(proc)
            return saw_done, need_launch, session_gone, 124
        try:
            item = line_q.get(timeout=min(silence_limit, remaining))
        except queue.Empty:
            _kill_proc_group(proc)
            return saw_done, need_launch, session_gone, 125
        if item is None:
            break
        if item:
            logger(item)
        if "[voxtune:all_done]" in item or "all_done=True" in item:
            saw_done = True
        if "[voxtune:need_launch]" in item:
            need_launch = True
        if (
            f"Session '{session}' not found" in item
            or "No active sessions" in item
            or "appears to be lost (404/401)" in item
        ):
            session_gone = True
            break

    try:
        rc = proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        _kill_proc_group(proc)
        rc = 1
    return saw_done, need_launch, session_gone, rc


def _maybe_export_local_coreai(
    repo_dir: Path,
    mirror_dir: Path,
    local_coreai_python: str | None,
    config_rel: str,
    logger: Callable[[str], None],
) -> bool:
    if not local_coreai_python:
        return True
    ckpt = mirror_dir / "best.pt"
    if not ckpt.is_file():
        logger("[coreai] skipped local export (best.pt missing in mirror_dir)")
        return False
    out_dir = mirror_dir / "coreai_pack"
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo_dir / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    cmd = [
        local_coreai_python,
        str(repo_dir / "scripts" / "export_coreai.py"),
        "--config",
        str(repo_dir / config_rel),
        "--checkpoint",
        str(ckpt),
        "--out-dir",
        str(out_dir),
    ]
    logger(f"[coreai] building local Apple 27 CoreAI pack: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(repo_dir), env=env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        logger(f"[coreai] FAILED rc={res.returncode}: {(res.stderr or res.stdout)[-400:]}")
        return False
    logger(f"[coreai] export succeeded -> {out_dir / 'model.aimodel'}")
    return True


def watch_and_finish(
    colab_bin: str,
    session: str,
    repo_dir: Path,
    mirror_dir: Path,
    *,
    config_rel: str = "configs/voxtune_v1_a100.yaml",
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR,
    run_tag: str = "v1",
    ticks: int = 24,
    interval_sec: int = 25,
    multitrack_pt_dirs: list[str] | None = None,
    multitrack_val_pt: str = "/content/corpus_v3/val_gold_musdb18hq.pt",
    local_coreai_python: str | None = None,
    post_complete_argv: list[str] | None = None,
    post_complete_env: dict[str, str] | None = None,
    logger: Callable[[str], None] = print,
) -> int:
    if not deploy_pipeline(
        colab_bin,
        session,
        repo_dir,
        config_rel=config_rel,
        remote_repo_dir=remote_repo_dir,
        run_tag=run_tag,
        multitrack_pt_dirs=multitrack_pt_dirs,
        multitrack_val_pt=multitrack_val_pt,
        logger=logger,
    ):
        logger("[watch] initial deploy failed; entering probe loop to retry...")

    cycle = 0
    consecutive_errors = 0
    while True:
        cycle += 1
        saw_done, need_launch, session_gone, rc = _run_probe_cycle(
            colab_bin,
            session,
            cycle,
            remote_repo_dir=remote_repo_dir,
            run_tag=run_tag,
            ticks=ticks,
            interval_sec=interval_sec,
            logger=logger,
        )
        if session_gone and not _verify_session_alive(colab_bin, session):
            logger(f"[watch] session '{session}' confirmed gone; exiting.")
            return 1

        if saw_done:
            mirror_artifacts(
                colab_bin, session, mirror_dir, include_final=True, run_tag=run_tag, logger=logger
            )
            _maybe_export_local_coreai(repo_dir, mirror_dir, local_coreai_python, config_rel, logger)
            logger("VOXTUNE_QUEUE_COMPLETE")
            if post_complete_argv:
                child_env = os.environ.copy()
                if post_complete_env:
                    child_env.update(post_complete_env)
                logger(f"[handoff] launching post-complete continuation command: {post_complete_argv}")
                return int(subprocess.call(post_complete_argv, env=child_env))
            return 0

        if rc == 0:
            consecutive_errors = 0
            if need_launch:
                deploy_pipeline(
                    colab_bin,
                    session,
                    repo_dir,
                    config_rel=config_rel,
                    remote_repo_dir=remote_repo_dir,
                    run_tag=run_tag,
                    multitrack_pt_dirs=multitrack_pt_dirs,
                    multitrack_val_pt=multitrack_val_pt,
                    logger=logger,
                )
            else:
                mirror_artifacts(
                    colab_bin, session, mirror_dir, include_final=False, run_tag=run_tag, logger=logger
                )
            time.sleep(3)
        else:
            consecutive_errors += 1
            if consecutive_errors >= 5 and not _verify_session_alive(colab_bin, session):
                logger(f"[watch] session '{session}' lost after {consecutive_errors} errors; exiting.")
                return 1
            time.sleep(min(30, 5 * consecutive_errors))


def _cmd_pack_source(args: argparse.Namespace) -> int:
    meta = pack_source_archive(Path(args.repo_dir), Path(args.out))
    print(f"PACK_OK path={meta['path']} files={meta['file_count']} bytes={meta['size_bytes']} sha256={meta['sha256']}")
    return 0


def _cmd_sync_code(args: argparse.Namespace) -> int:
    ok = sync_code_to_remote(
        resolve_colab_bin(args.colab_bin),
        args.session,
        Path(args.repo_dir),
        remote_repo_dir=args.remote_repo_dir,
    )
    return 0 if ok else 1


def _cmd_deploy(args: argparse.Namespace) -> int:
    ok = deploy_pipeline(
        resolve_colab_bin(args.colab_bin),
        args.session,
        Path(args.repo_dir),
        config_rel=args.config,
        remote_repo_dir=args.remote_repo_dir,
        run_tag=args.run_tag,
        multitrack_pt_dirs=list(args.multitrack_pt_dir),
        multitrack_val_pt=args.multitrack_val_pt,
    )
    return 0 if ok else 1


def _cmd_watch(args: argparse.Namespace) -> int:
    mirror_dir = Path(args.mirror_dir)
    logger = _make_logger(mirror_dir / "voxtune_queue.log")
    return watch_and_finish(
        resolve_colab_bin(args.colab_bin),
        args.session,
        Path(args.repo_dir),
        mirror_dir,
        config_rel=args.config,
        remote_repo_dir=args.remote_repo_dir,
        run_tag=args.run_tag,
        ticks=args.ticks,
        interval_sec=args.interval_sec,
        multitrack_pt_dirs=list(args.multitrack_pt_dir),
        multitrack_val_pt=args.multitrack_val_pt,
        local_coreai_python=args.local_coreai_python,
        post_complete_argv=parse_post_complete_argv(args.post_complete_exec_json),
        post_complete_env=parse_env_pairs(args.post_complete_env),
        logger=logger,
    )


def _cmd_queue_and_watch(args: argparse.Namespace) -> int:
    mirror_dir = Path(args.mirror_dir)
    mirror_dir.mkdir(parents=True, exist_ok=True)
    logger = _make_logger(mirror_dir / "voxtune_queue.log")
    colab_bin = resolve_colab_bin(args.colab_bin)
    wait_files = [Path(p) for p in args.wait_for_local_file]
    wait_log = Path(args.wait_for_log_file) if args.wait_for_log_file else None
    wait_markers = list(args.wait_for_log_marker)
    pre_dl_pairs = parse_download_specs(args.pre_handoff_download)
    post_argv = parse_post_complete_argv(args.post_complete_exec_json)
    post_env = parse_env_pairs(args.post_complete_env)

    logger(
        f"[queue] started passive queue-and-watch for session='{args.session}' "
        f"run_tag='{args.run_tag}' upstream_pid={args.upstream_pid} grace={args.post_ready_grace_sec}s "
        f"wait_files={[str(p) for p in wait_files]} wait_log={wait_log} markers={wait_markers}"
    )

    ok = wait_for_local_files(
        wait_files,
        wait_log_file=wait_log,
        wait_log_markers=wait_markers,
        poll_sec=float(args.poll_local_sec),
        upstream_pid=args.upstream_pid,
        colab_bin=colab_bin,
        session=args.session,
        fallback_remote_done_flag=args.fallback_remote_done_flag,
        logger=logger,
    )
    if not ok:
        return 1

    if args.post_ready_grace_sec > 0:
        logger(f"[handoff] waiting {args.post_ready_grace_sec}s post-trigger grace window...")
        time.sleep(float(args.post_ready_grace_sec))

    if args.retire_local_pid:
        _retire_local_watcher_pid(int(args.retire_local_pid), logger)
        time.sleep(3.0)

    if args.retire_remote_pid_file or args.cleanup_remote_path:
        retire_remote_pid_and_cleanup(
            colab_bin,
            args.session,
            remote_pid_file=args.retire_remote_pid_file,
            cleanup_remote_paths=list(args.cleanup_remote_path),
            logger=logger,
        )

    if pre_dl_pairs:
        run_pre_handoff_downloads(colab_bin, args.session, pre_dl_pairs, logger=logger)

    return watch_and_finish(
        colab_bin,
        args.session,
        Path(args.repo_dir),
        mirror_dir,
        config_rel=args.config,
        remote_repo_dir=args.remote_repo_dir,
        run_tag=args.run_tag,
        ticks=args.ticks,
        interval_sec=args.interval_sec,
        multitrack_pt_dirs=list(args.multitrack_pt_dir),
        multitrack_val_pt=args.multitrack_val_pt,
        local_coreai_python=args.local_coreai_python,
        post_complete_argv=post_argv,
        post_complete_env=post_env,
        logger=logger,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    default_repo = str(_default_repo_dir())
    parser = argparse.ArgumentParser(description="VoxTune Colab queue & operations CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("pack-source")
    p_pack.add_argument("--repo-dir", default=default_repo)
    p_pack.add_argument("--out", required=True)
    p_pack.set_defaults(func=_cmd_pack_source)

    p_sync = sub.add_parser("sync-code")
    p_sync.add_argument("--session", required=True)
    p_sync.add_argument("--repo-dir", default=default_repo)
    p_sync.add_argument("--remote-repo-dir", default=DEFAULT_REMOTE_REPO_DIR)
    p_sync.add_argument("--colab-bin", default=None)
    p_sync.set_defaults(func=_cmd_sync_code)

    p_dep = sub.add_parser("deploy")
    p_dep.add_argument("--session", required=True)
    p_dep.add_argument("--repo-dir", default=default_repo)
    p_dep.add_argument("--config", default="configs/voxtune_v1_a100.yaml")
    p_dep.add_argument("--remote-repo-dir", default=DEFAULT_REMOTE_REPO_DIR)
    p_dep.add_argument("--run-tag", default="v1")
    p_dep.add_argument("--multitrack-pt-dir", action="append", default=["/content/corpus_v3/shards"])
    p_dep.add_argument("--multitrack-val-pt", default="/content/corpus_v3/val_gold_musdb18hq.pt")
    p_dep.add_argument("--colab-bin", default=None)
    p_dep.set_defaults(func=_cmd_deploy)

    p_watch = sub.add_parser("watch")
    p_watch.add_argument("--session", required=True)
    p_watch.add_argument("--repo-dir", default=default_repo)
    p_watch.add_argument("--mirror-dir", required=True)
    p_watch.add_argument("--config", default="configs/voxtune_v1_a100.yaml")
    p_watch.add_argument("--remote-repo-dir", default=DEFAULT_REMOTE_REPO_DIR)
    p_watch.add_argument("--run-tag", default="v1")
    p_watch.add_argument("--ticks", type=int, default=24)
    p_watch.add_argument("--interval-sec", type=int, default=25)
    p_watch.add_argument("--multitrack-pt-dir", action="append", default=["/content/corpus_v3/shards"])
    p_watch.add_argument("--multitrack-val-pt", default="/content/corpus_v3/val_gold_musdb18hq.pt")
    p_watch.add_argument("--local-coreai-python", default=None)
    p_watch.add_argument("--post-complete-exec-json", default=None)
    p_watch.add_argument("--post-complete-env", action="append", default=[])
    p_watch.add_argument("--colab-bin", default=None)
    p_watch.set_defaults(func=_cmd_watch)

    p_q = sub.add_parser("queue-and-watch")
    p_q.add_argument("--session", required=True)
    p_q.add_argument("--repo-dir", default=default_repo)
    p_q.add_argument("--mirror-dir", required=True)
    p_q.add_argument("--config", default="configs/voxtune_v1_a100.yaml")
    p_q.add_argument("--remote-repo-dir", default=DEFAULT_REMOTE_REPO_DIR)
    p_q.add_argument("--run-tag", default="v1")
    p_q.add_argument("--wait-for-local-file", action="append", default=[])
    p_q.add_argument("--wait-for-log-file", default=None)
    p_q.add_argument("--wait-for-log-marker", action="append", default=[])
    p_q.add_argument("--poll-local-sec", type=float, default=30.0)
    p_q.add_argument("--upstream-pid", type=int, default=None)
    p_q.add_argument("--retire-local-pid", type=int, default=None)
    p_q.add_argument("--retire-remote-pid-file", default=None)
    p_q.add_argument("--cleanup-remote-path", action="append", default=[])
    p_q.add_argument("--pre-handoff-download", action="append", default=[])
    p_q.add_argument("--fallback-remote-done-flag", default=None)
    p_q.add_argument("--post-ready-grace-sec", type=int, default=90)
    p_q.add_argument("--ticks", type=int, default=24)
    p_q.add_argument("--interval-sec", type=int, default=25)
    p_q.add_argument("--multitrack-pt-dir", action="append", default=["/content/corpus_v3/shards"])
    p_q.add_argument("--multitrack-val-pt", default="/content/corpus_v3/val_gold_musdb18hq.pt")
    p_q.add_argument("--local-coreai-python", default=None)
    p_q.add_argument("--post-complete-exec-json", default=None)
    p_q.add_argument("--post-complete-env", action="append", default=[])
    p_q.add_argument("--colab-bin", default=None)
    p_q.set_defaults(func=_cmd_queue_and_watch)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    rc = int(args.func(args))
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
