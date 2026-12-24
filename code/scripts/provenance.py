"""Code version recorded in every result row (git_hash column).

Returns the short hash of HEAD, with "-dirty" when the code that produces results (ecarl/, configs/ and the experiment
scripts below; not the analysis scripts) has uncommitted changes, or "nogit" outside a git repository.
"""
import os, subprocess

CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PRODUCERS = ("evaluate.py", "tune.py", "train.py", "marginals.py", "select_holdout.py", "rejections.py",
             "write_gen.py", "provenance.py")


def _git(*args):
    return subprocess.run(["git", *args], cwd=CODE, capture_output=True, text=True, timeout=10)


def git_hash():
    try:
        h = _git("rev-parse", "--short", "HEAD")
        if h.returncode != 0:
            return "nogit"
        dirty = _git("status", "--porcelain", "--", "ecarl", "configs", *[f"scripts/{f}" for f in PRODUCERS]).stdout.strip()
        return h.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def n_workers(default):
    """Number of worker processes: environment variable EVRP_WORKERS if set, else the given default."""
    v = os.environ.get("EVRP_WORKERS", "").strip()
    return int(v) if v else default
