"""Run a sandboxed Codex training handoff after the current AMASS pipeline succeeds."""
from __future__ import annotations

import csv
import fcntl
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
LOG = OUTPUT / "amass_project_full.log"
INDEX = OUTPUT / "amass_project_all" / "dataset_index.csv"
PROMPT = """Continue the project after AMASS generation. Work only in this worktree.
Read README.md and inspect outputs/amass_project_full.log and outputs/amass_project_all/dataset_index.csv.
Confirm generation and validation completed, inspect any failures and data quality before training.
The new project placement has left and right upper arm, forearm and wrist sensors on the outside;
the two torso sensors are on the front abdomen and chest. Existing sensor_names preserve legacy names;
sensor_locations contains the actual layout. Sensor attachment axes are only approximations.
Train and compare the existing TCN on the completed project dataset, with identical subject-disjoint
splits and seed, first without augmentation and then with --aug-rot-max-deg 10. Use the existing
train-tcn command and separate new output checkpoint names so no existing models are overwritten.
Use available compute, log commands and progress, evaluate both on untouched validation/test data,
and write a concise local report comparing results and limitations. If data, authentication, runtime,
resources or validation prevent safe execution, record the concrete problem instead of claiming success.
Do not send messages, commit, push, deploy, change system settings, or access unrelated projects.
"""


def logged_in_cli() -> str | None:
    """Prefer the user's terminal CLI, then the VS Code CLI; never require sudo."""
    override = os.environ.get("AMASS_CODEX_BIN")
    extensions = Path.home() / ".vscode" / "extensions"
    bundled = sorted(extensions.glob("openai.chatgpt-*/bin/linux-x86_64/codex"), reverse=True)
    candidates = ([override] if override else []) + [str(Path.home() / ".local/bin/codex")]
    candidates += [str(path) for path in bundled]
    fallback = shutil.which("codex")
    if fallback:
        candidates.append(fallback)
    for binary in candidates:
        try:
            result = subprocess.run([binary, "login", "status"], cwd=ROOT, check=False,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            continue
        if result.returncode == 0:
            return binary
    return None


def main() -> int:
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "amass_training_handoff.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("A handoff is already running.", flush=True)
            return 1
        print("Waiting for AMASS selection, generation and validation.", flush=True)
        while True:
            text = LOG.read_text(encoding="utf-8", errors="replace") if LOG.exists() else ""
            if "ALL_COMPLETE" in text:
                break
            if any(f"exit {n}" in text for n in range(1, 256)):
                print("AMASS pipeline failed; training handoff not started.", flush=True)
                return 1
            time.sleep(30)
        if not INDEX.is_file():
            print("Missing dataset index; training handoff not started.", flush=True)
            return 1
        with INDEX.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        if not rows or any(row.get("status") != "success" for row in rows):
            print("Dataset index contains failures or is empty; training handoff not started.", flush=True)
            return 1
        waiting_for_login = False
        while not (binary := logged_in_cli()):
            if not waiting_for_login:
                print("Codex CLI is not logged in; waiting for login.", flush=True)
                waiting_for_login = True
            time.sleep(60)
        print(f"Validated pipeline and {len(rows)} indexed motions; starting Codex CLI: {binary}", flush=True)
        result = subprocess.run(
            [binary, "exec", "--approve-for-me", "-C", str(ROOT), "-o",
             str(OUTPUT / "amass_training_handoff_result.md"), "-"],
            input=PROMPT, text=True, cwd=ROOT, check=False,
        )
        print(f"Codex CLI finished with exit code {result.returncode}.", flush=True)
        return result.returncode


if __name__ == "__main__":
    sys.exit(main())
