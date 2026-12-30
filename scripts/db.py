"""SQLite helpers shared by all scripts."""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id         TEXT PRIMARY KEY,
    title            TEXT,
    channel_id       TEXT,
    channel_title    TEXT,
    view_count       INTEGER,
    like_count       INTEGER,
    comment_count    INTEGER,
    subscriber_count INTEGER,
    published_at     TEXT,
    duration         TEXT,
    tags             TEXT,
    search_keyword   TEXT,
    collected_at     TEXT
);

CREATE TABLE IF NOT EXISTS keywords (
    keyword_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    keyword      TEXT UNIQUE,
    videos_found INTEGER DEFAULT 0,
    last_run     TEXT
);

-- Remembers which searches are finished, so a run that hits the daily quota
-- can simply be started again the next day and continue where it stopped.
CREATE TABLE IF NOT EXISTS search_progress (
    keyword         TEXT,
    search_order    TEXT,
    pages_done      INTEGER DEFAULT 0,
    next_page_token TEXT,
    finished        INTEGER DEFAULT 0,
    PRIMARY KEY (keyword, search_order)
);

-- Progress for Phase 1b (channel uploads), so it can resume after quota runs out.
CREATE TABLE IF NOT EXISTS channel_progress (
    channel_id       TEXT PRIMARY KEY,
    uploads_playlist TEXT,
    videos_fetched   INTEGER DEFAULT 0,
    next_page_token  TEXT,
    finished         INTEGER DEFAULT 0
);
"""


def connect(db_path=None):
    path = Path(db_path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn
