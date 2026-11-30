import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))  # import db, tools, agent from the project root

import db  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_db(monkeypatch):
    """Every test starts from the seed CSVs, in memory."""
    monkeypatch.setenv("ASSETS_DB", ":memory:")
    for name in ("API_TOKEN", "UI_PASSWORD", "DEPLOYED", "EMBED_API",
                 "GROQ_FALLBACK_MODELS", "OMNIROUTE_API_KEY"):   # whatever is in .env, tests start open
        monkeypatch.setenv(name, "")
    db.init_db()
    yield
