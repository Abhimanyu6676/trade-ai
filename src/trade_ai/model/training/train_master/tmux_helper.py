"""Manage detached tmux jobs used by the training coordinator."""

from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from trade_ai.logger import logger


@dataclass(frozen=True)
class TmuxJob:
    """Identify one detached stage and the files used to report its result."""

    name: str
    session_name: str
    log_path: Path
    status_path: Path


class TmuxJobManager:
    """Start Python training stages in visible, detachable tmux sessions."""

    def __init__(self, log_root: Path, *, working_directory: Path) -> None:
        """Create a unique run directory for per-stage logs and exit statuses."""
        self.run_id = uuid.uuid4().hex[:10]
        self.run_directory = log_root / self.run_id
        self.run_directory.mkdir(parents=True, exist_ok=True)
        self.working_directory = working_directory

    def start(self, name: str, worker_arguments: Sequence[str]) -> TmuxJob:
        """Launch one worker with tee logging and a status file for the parent."""
        tmux_path = shutil.which("tmux")
        if tmux_path is None:
            raise RuntimeError("tmux is required to run detached training stages.")

        # Give each worker a stable session name while separating repeated runs.
        safe_name = "".join(
            char if char.isalnum() or char == "-" else "-" for char in name
        )
        session_name = f"trade-ai-{safe_name}-{self.run_id}"
        log_path = self.run_directory / f"{safe_name}.log"
        status_path = self.run_directory / f"{safe_name}.status"
        job = TmuxJob(name, session_name, log_path, status_path)

        # The Python worker writes its exit code; tee keeps the same output visible in tmux.
        command = [
            sys.executable,
            "-m",
            "trade_ai.model.training.train_master.index",
            "--multi-thread",
            "worker",
            *worker_arguments,
            "--status-file",
            str(status_path),
        ]
        pipeline = f"{shlex.join(command)} 2>&1 | tee -a {shlex.quote(str(log_path))}"
        shell_command = f"bash -o pipefail -c {shlex.quote(pipeline)}"

        # Starting detached sessions lets the parent coordinate jobs while users attach independently.
        try:
            subprocess.run(
                [
                    tmux_path,
                    "new-session",
                    "-d",
                    "-s",
                    session_name,
                    "-c",
                    str(self.working_directory),
                    shell_command,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as error:
            detail = error.stderr.strip() or error.stdout.strip()
            raise RuntimeError(
                f"Could not start tmux session {session_name}: {detail}"
            ) from error
        except OSError as error:
            raise RuntimeError(
                f"Could not start tmux session {session_name}: {error}"
            ) from error

        logger.info(
            "Started %s in tmux session %s; log: %s",
            name,
            session_name,
            log_path,
        )
        logger.info("Attach with: tmux attach -t %s", session_name)
        logger.info(
            "Switch from another tmux session with: tmux switch-client -t %s",
            session_name,
        )
        logger.info("Stop gracefully with: tmux send-keys -t %s C-c", session_name)
        return job

    def wait(
        self, jobs: Sequence[TmuxJob], *, poll_seconds: float = 1.0
    ) -> dict[str, int]:
        """Wait for every started worker and return its process exit code."""
        pending = {job.name: job for job in jobs}
        results: dict[str, int] = {}
        tmux_path = shutil.which("tmux")

        # Poll statuses so both directional jobs can finish independently while the parent waits.
        while pending:
            for name, job in tuple(pending.items()):
                if job.status_path.exists():
                    try:
                        results[name] = int(
                            job.status_path.read_text(encoding="utf-8").strip()
                        )
                    except OSError, ValueError:
                        logger.exception("Could not read the status for %s.", name)
                        results[name] = 2
                    del pending[name]
                    logger.info("Worker %s exited with status %s.", name, results[name])
                    continue

                # A vanished session without a status means the worker could not report completion.
                session_running = False
                if tmux_path is not None:
                    try:
                        session_running = (
                            subprocess.run(
                                [tmux_path, "has-session", "-t", job.session_name],
                                check=False,
                                capture_output=True,
                            ).returncode
                            == 0
                        )
                    except OSError:
                        logger.exception(
                            "Could not check tmux session %s.", job.session_name
                        )

                if not session_running:
                    logger.error(
                        "Session %s ended without a status file; inspect %s.",
                        job.session_name,
                        job.log_path,
                    )
                    results[name] = 2
                    del pending[name]

            if pending:
                time.sleep(poll_seconds)

        return results
