# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only remote VM worker executed on Colab GPU runtimes via `python -m voxtune.remote_worker`."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REQUIRED_RUNTIME_PACKAGES: tuple[tuple[str, str], ...] = (
    ("torchfcpe", "torchfcpe"),
    ("onnx", "onnx"),
    ("onnxruntime", "onnxruntime"),
    ("soundfile", "soundfile"),
    ("yaml", "pyyaml"),
    ("scipy", "scipy"),
)
STATUS_MARKERS: tuple[str, ...] = (
    "[voxtune-pipeline]",
    "[gtsinger]",
    "[multitrack]",
    "[S1 ep ",
    "[S2 ep ",
    "=== [",
)


def read_pid_file(path: Path) -> int:
    if not path.is_file():
        return -1
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return -1


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def tail_log_delta(log_path: Path, offset_path: Path) -> str:
    if not log_path.is_file():
        return ""
    offset = 0
    if offset_path.is_file():
        try:
            offset = max(0, int(offset_path.read_text(encoding="utf-8").strip()))
        except (OSError, ValueError):
            offset = 0
    size = log_path.stat().st_size
    if size < offset:
        offset = 0
    if size <= offset:
        return ""
    with log_path.open("rb") as fh:
        fh.seek(offset)
        chunk = fh.read(size - offset)
    offset_path.parent.mkdir(parents=True, exist_ok=True)
    offset_path.write_text(str(size), encoding="utf-8")
    return chunk.decode("utf-8", errors="replace")


def extract_latest_status_line(log_path: Path, tail_lines: int = 80, max_chars: int = 160) -> str:
    if not log_path.is_file():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-tail_lines:]
    except OSError:
        return ""
    for ln in reversed(lines):
        if any(m in ln for m in STATUS_MARKERS):
            return ln.split("\r")[-1].strip()[:max_chars]
    return ""


def atomic_copy_file(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copy2(src, tmp)
        tmp.replace(dst)
        return True
    except OSError:
        return False


def query_gpu_telemetry() -> str:
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except Exception as exc:
        return f"err:{exc}"


def reassemble_chunks(
    dst: Path,
    part_paths: list[Path],
    expected_size: int,
    expected_sha256: str,
) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    hasher = hashlib.sha256()
    total = 0
    try:
        with tmp.open("wb") as out:
            for part in part_paths:
                data = part.read_bytes()
                out.write(data)
                hasher.update(data)
                total += len(data)
        digest = hasher.hexdigest()
        if total != expected_size:
            raise ValueError(f"size mismatch: {total} != {expected_size}")
        if digest != expected_sha256:
            raise ValueError(f"sha256 mismatch: {digest} != {expected_sha256}")
        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    for part in part_paths:
        part.unlink(missing_ok=True)
    return digest


def _ensure_runtime_packages() -> None:
    missing: list[str] = []
    for mod_name, pip_name in REQUIRED_RUNTIME_PACKAGES:
        try:
            importlib.import_module(mod_name)
        except ImportError:
            missing.append(pip_name)
    if missing:
        print(f"[voxtune:worker] installing missing packages: {', '.join(missing)}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _cmd_probe(args: argparse.Namespace) -> int:
    log_path = Path(args.log_path)
    offset_path = Path(args.offset_path)
    pid_path = Path(args.pid_path)
    done_flag = Path(args.done_flag)
    drive_log_path = Path(args.drive_log_path) if args.drive_log_path else None

    ticks = max(1, int(args.ticks))
    interval_sec = max(0.0, float(args.interval_sec))
    emitted_done = False

    for tick in range(ticks):
        delta = tail_log_delta(log_path, offset_path)
        if delta:
            sys.stdout.write(delta)
            sys.stdout.flush()

        is_done = done_flag.is_file()
        if is_done and not emitted_done:
            print("[voxtune:all_done]", flush=True)
            emitted_done = True

        pid = read_pid_file(pid_path)
        alive = is_pid_alive(pid)

        if not is_done and not alive:
            print("[voxtune:need_launch]", flush=True)
            return 0

        if tick % 2 == 0:
            gpu = query_gpu_telemetry()
            last_ln = extract_latest_status_line(log_path)
            tag = "standby" if is_done else "alive"
            print(
                f"[voxtune:{tag}] pid={pid} alive={alive} all_done={is_done} gpu=({gpu}) {last_ln}",
                flush=True,
            )
            if drive_log_path is not None and drive_log_path.parent.parent.parent.is_dir():
                atomic_copy_file(log_path, drive_log_path)

        if is_done:
            if drive_log_path is not None and drive_log_path.parent.parent.parent.is_dir():
                atomic_copy_file(log_path, drive_log_path)
            return 0

        if tick + 1 < ticks and interval_sec > 0.0:
            time.sleep(interval_sec)

    return 0


def _cmd_launch(args: argparse.Namespace) -> int:
    repo_dir = Path(args.repo_dir)
    script = repo_dir / "scripts" / "run_a100_pipeline.py"
    if not script.is_file():
        raise FileNotFoundError(f"Missing remote pipeline script: {script}")

    _ensure_runtime_packages()

    pid_path = Path(args.pid_path)
    log_path = Path(args.log_path)
    done_flag = Path(args.done_flag)
    offset_path = Path(args.offset_path)

    existing_pid = read_pid_file(pid_path)
    if is_pid_alive(existing_pid):
        print(f"[voxtune:already_running] pid={existing_pid}", flush=True)
        return 0

    if done_flag.is_file():
        print("[voxtune:all_done]", flush=True)
        return 0

    log_path.parent.mkdir(parents=True, exist_ok=True)
    offset_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo_dir / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable,
        "-u",
        str(script),
        "--repo-dir",
        str(repo_dir),
        "--config",
        args.config,
        "--done-flag",
        str(done_flag),
    ]
    if args.corpus_dir:
        cmd.extend(["--corpus-dir", str(args.corpus_dir)])
    if args.run_dir:
        cmd.extend(["--run-dir", str(args.run_dir)])
    if args.drive_root:
        cmd.extend(["--drive-root", str(args.drive_root)])
    for mt_dir in args.multitrack_pt_dir:
        cmd.extend(["--multitrack-pt-dir", mt_dir])
    if args.multitrack_val_pt:
        cmd.extend(["--multitrack-val-pt", args.multitrack_val_pt])

    log_fh = log_path.open("ab")
    proc = subprocess.Popen(
        cmd,
        cwd=str(repo_dir),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    log_fh.close()
    pid_path.write_text(str(proc.pid), encoding="utf-8")
    print(f"[voxtune:launched] pid={proc.pid} log={log_path}", flush=True)
    return 0


def _cmd_reassemble(args: argparse.Namespace) -> int:
    digest = reassemble_chunks(
        Path(args.dst),
        [Path(p) for p in args.parts],
        int(args.expected_size),
        str(args.expected_sha256),
    )
    print(f"REASSEMBLED_OK {args.dst} bytes={args.expected_size} sha256={digest[:12]}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="VoxTune remote Colab worker")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe")
    p_probe.add_argument("--log-path", default="/content/voxtune_v1.log")
    p_probe.add_argument("--offset-path", default="/content/voxtune_v1.offset")
    p_probe.add_argument("--pid-path", default="/content/voxtune_v1.pid")
    p_probe.add_argument("--done-flag", default="/content/ALL_DONE_VOXTUNE_V1")
    p_probe.add_argument("--drive-log-path", default="/content/drive/MyDrive/VoxTune/v1/logs/voxtune_v1.log")
    p_probe.add_argument("--ticks", type=int, default=24)
    p_probe.add_argument("--interval-sec", type=int, default=25)
    p_probe.set_defaults(func=_cmd_probe)

    p_launch = sub.add_parser("launch")
    p_launch.add_argument("--repo-dir", default="/content/voxtune")
    p_launch.add_argument("--config", default="configs/voxtune_v1_a100.yaml")
    p_launch.add_argument("--log-path", default="/content/voxtune_v1.log")
    p_launch.add_argument("--offset-path", default="/content/voxtune_v1.offset")
    p_launch.add_argument("--pid-path", default="/content/voxtune_v1.pid")
    p_launch.add_argument("--done-flag", default="/content/ALL_DONE_VOXTUNE_V1")
    p_launch.add_argument("--corpus-dir", default=None)
    p_launch.add_argument("--run-dir", default=None)
    p_launch.add_argument("--drive-root", default=None)
    p_launch.add_argument("--multitrack-pt-dir", action="append", default=["/content/corpus_v3/shards"])
    p_launch.add_argument("--multitrack-val-pt", default="/content/corpus_v3/val_gold_musdb18hq.pt")
    p_launch.set_defaults(func=_cmd_launch)

    p_re = sub.add_parser("reassemble")
    p_re.add_argument("--dst", required=True)
    p_re.add_argument("--expected-size", type=int, required=True)
    p_re.add_argument("--expected-sha256", required=True)
    p_re.add_argument("--parts", nargs="+", required=True)
    p_re.set_defaults(func=_cmd_reassemble)

    args = parser.parse_args(argv)
    rc = int(args.func(args))
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
