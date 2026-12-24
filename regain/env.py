"""Machine-specific settings come from the environment, read once from <repo>/.env (see .env.example).

Variables already set in the environment take precedence over the file.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_loaded = False


def load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    global _loaded
    os.environ.setdefault("REGAIN_REPO", str(REPO_ROOT))     # configs refer to repo files as ${REGAIN_REPO}/...
    if _loaded or not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip().removeprefix("export ").strip(), value.strip().strip("'\"")
        os.environ.setdefault(key, os.path.expandvars(value))
    _loaded = True
