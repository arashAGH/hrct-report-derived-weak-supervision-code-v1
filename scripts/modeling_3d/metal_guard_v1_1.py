#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Immediate combined stdout/stderr Metal-marker guard for the 5×16 Subvolume 3D
Epoch-Segmented Recovery Arm-A worker.

The child Trainer is terminated on the first forbidden Metal marker.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time


MARKERS = {
    "command_buffer_error": (
        "command buffer exited with error status"
    ),
    "impacting_interactivity": (
        "kiogpucommandbuffercallbackerrorimpactinginteractivity"
    ),
    "mps_operations_incomplete": (
        "the metal performance shaders operations encoded on it "
        "may not have completed"
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(
    path: Path,
    value: dict,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as file_object:
        temporary = Path(file_object.name)
        json.dump(
            value,
            file_object,
            ensure_ascii=False,
            indent=2,
        )
        file_object.write("\n")

    os.replace(temporary, path)


def terminate_process_group(
    process: subprocess.Popen,
) -> None:
    if process.poll() is not None:
        return

    try:
        os.killpg(
            process.pid,
            signal.SIGTERM,
        )
    except ProcessLookupError:
        return

    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(
                process.pid,
                signal.SIGKILL,
            )
        except ProcessLookupError:
            pass
        process.wait()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log-path",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--invalidation-path",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
    )
    args = parser.parse_args()

    command = list(args.command)

    if command and command[0] == "--":
        command = command[1:]

    if not command:
        raise RuntimeError(
            "Child command is missing."
        )

    args.log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
        env=os.environ.copy(),
    )

    marker_name = None
    marker_line = None
    interrupted = False

    def interruption_handler(signum, frame):
        del frame
        raise KeyboardInterrupt(f"signal={signum}")

    for handled_signal in (
        signal.SIGINT,
        signal.SIGTERM,
        signal.SIGHUP,
    ):
        signal.signal(
            handled_signal,
            interruption_handler,
        )

    try:
        with args.log_path.open(
            "w",
            encoding="utf-8",
            buffering=1,
        ) as log_file:
            assert process.stdout is not None

            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_file.write(line)
                log_file.flush()

                lowered = line.lower()

                for name, marker in MARKERS.items():
                    if marker in lowered:
                        marker_name = name
                        marker_line = line.rstrip()
                        break

                if marker_name is not None:
                    terminate_process_group(
                        process
                    )
                    break

            if marker_name is None:
                return_code = process.wait()
            else:
                return_code = process.returncode

    except KeyboardInterrupt:
        interrupted = True
        terminate_process_group(process)
        return_code = 130
        print(
            "\nARM-B MEDICALNET GUARD: normal interruption received; "
            "child process group was stopped cleanly.",
            flush=True,
        )

    finally:
        if process.poll() is None:
            terminate_process_group(process)

    if interrupted:
        raise SystemExit(130)

    if marker_name is not None:
        invalidation = {
            "status": (
                "RUN_INVALIDATED_BY_METAL_MARKER"
            ),
            "created_utc": utc_now(),
            "marker_name": marker_name,
            "marker_line": marker_line,
            "child_return_code": (
                return_code
            ),
            "log_path": str(
                args.log_path
            ),
            "command": command,
            "resume_prohibited_until_recovery_audit": True,
            "automatic_continuation_prohibited": True,
        }
        atomic_write_json(
            args.invalidation_path,
            invalidation,
        )
        print(
            "\nMETAL GUARD: forbidden marker detected; "
            "Arm-B MedicalNet worker was terminated.",
            flush=True,
        )
        raise SystemExit(90)

    raise SystemExit(return_code)


if __name__ == "__main__":
    main()
