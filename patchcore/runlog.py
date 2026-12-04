"""Give every run its own results folder so no run overwrites another.

make_run_dir() creates results/<YYYYmmdd-HHMMSS>_<name>/ and writes:
  config.json  every command-line argument, plus git commit, device and library versions
  run.log      a copy of everything the run prints
"""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def _git(repo, *args):
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def make_run_dir(base, name, args, repo):
    """Create a fresh, timestamped run folder, record the configuration and tee stdout/stderr
    into run.log. Returns the folder's Path."""
    import torch  # local import: keeps this module light

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(base) / f"{stamp}_{name}"
    n = 1
    while out.exists():                      # two runs started in the same second
        n += 1
        out = Path(base) / f"{stamp}_{name}_{n}"
    out.mkdir(parents=True)

    device = getattr(args, "device", "")
    config = dict(
        args=vars(args),
        command=" ".join(sys.argv),
        started=time.strftime("%Y-%m-%d %H:%M:%S"),
        git_branch=_git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        git_commit=_git(repo, "rev-parse", "HEAD"),
        git_uncommitted_changes=bool(_git(repo, "status", "--porcelain")),
        python=platform.python_version(),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name() if str(device).startswith("cuda") and torch.cuda.is_available() else "",
    )
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    log = open(out / "run.log", "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log)
    sys.stderr = _Tee(sys.__stderr__, log)
    print(f"run folder: {out}")
    return out
