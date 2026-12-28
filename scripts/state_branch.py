"""Keep the working copy of the tables (see agentweather/store/mirror_store.py) on the `store` branch.

    python scripts/state_branch.py pull            # branch -> state/  (first time: read from Hopsworks)
    python scripts/state_branch.py push            # state/ -> branch, as a single commit
    python scripts/state_branch.py add TABLE FILE  # merge rows from a parquet file into state/

The workflows that push share one concurrency group, so only one of them writes at a time."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
import pandas as pd  # noqa: E402
from agentweather.store.mirror_store import KEYS, MirrorStore  # noqa: E402

BRANCH = "store"
NO_DEPLOY = '{"git":{"deploymentEnabled":false}}\n'  # Vercel must not build this branch


def remote():
    if os.getenv("STATE_REMOTE"):
        return os.environ["STATE_REMOTE"]
    token, repo = os.environ["GITHUB_TOKEN"], os.environ["GITHUB_REPOSITORY"]
    return f"https://x-access-token:{token}@github.com/{repo}.git"


def git(*args):
    done = subprocess.run(["git", *args], capture_output=True, text=True)
    if done.returncode:
        message = done.stderr.replace(os.getenv("GITHUB_TOKEN") or "\0", "***")
        sys.exit(f"git {args[0]} failed: {message.strip()}")
    return done.stdout


def restore(store, source):
    """First run: copy every table out of Hopsworks. Any failed read stops the job."""
    for name in KEYS:
        df = source.read(name)
        store.seed(name, df)
        print(f"restored {name}: {len(df)} rows")


def pull(store, source=None):
    # a failure here must stop the job: treating it as "no branch yet" would overwrite the branch
    if git("ls-remote", "--heads", remote(), BRANCH).strip():
        with tempfile.TemporaryDirectory() as tmp:
            git("init", "-q", "--bare", tmp)
            git(f"--git-dir={tmp}", "fetch", "-q", "--depth", "1", remote(), BRANCH)
            git(f"--git-dir={tmp}", f"--work-tree={store.root}", "checkout", "-q", "-f", "FETCH_HEAD", "--", ".")
        return
    if source is None:
        from agentweather.store.hopsworks_store import HopsworksStore
        source = HopsworksStore()
    restore(store, source)


def push(store):
    if not (store.root / "weather_features.parquet").exists():
        sys.exit("state/ has no weather_features; refusing to overwrite the branch")
    (store.root / "web").mkdir(exist_ok=True)
    for folder in (store.root, store.root / "web"):
        (folder / "vercel.json").write_text(NO_DEPLOY)
    with tempfile.TemporaryDirectory() as tmp:
        repo = [f"--git-dir={tmp}", f"--work-tree={store.root}"]
        git("init", "-q", "--bare", tmp)
        git(*repo, "add", "-A", "-f", ".")
        git(*repo, "-c", "user.name=github-actions[bot]",
            "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com",
            "commit", "-q", "-m", "Feature Store working copy")
        git(*repo, "push", "-q", "-f", remote(), f"HEAD:refs/heads/{BRANCH}")


if __name__ == "__main__":
    command, store = sys.argv[1], MirrorStore()
    if command == "pull":
        pull(store)
    elif command == "push":
        push(store)
    elif command == "add":
        table, path = sys.argv[2], Path(sys.argv[3])
        if path.exists():
            store.upsert(table, pd.read_parquet(path), key=KEYS[table])
    else:
        sys.exit(f"unknown command {command}")
