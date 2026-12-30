"""Project settings. The API key is read from the environment or a .env file,
never written in this file, so it can't leak into git."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

API_KEY = os.getenv("YOUTUBE_API_KEY", "")
DB_PATH = ROOT / "data" / "youtube_data.db"

KEYWORDS = [
    "machine learning tutorial",
    "deep learning explained",
    "ChatGPT tutorial",
    "artificial intelligence course",
    "neural network explained",
    "Python for AI",
    "LLM explained",
    "generative AI tutorial",
    "AI for beginners",
    "transformer model explained",
    "prompt engineering",
    "fine tuning LLM",
    "computer vision tutorial",
    "NLP tutorial",
    "AI tools 2025",
]

# --- Search settings -------------------------------------------------------
# YouTube returns at most 50 results per page and roughly 500 per query.
MAX_PAGES_PER_KEYWORD = 3          # 3 pages x 50 = up to 150 videos per keyword per order
# 15 keywords x 2 orders x 3 pages = 90 searches = 9,000 units: fits one day.
# Searching by "relevance" alone favours already-popular videos, which would
# make "top 10%" less meaningful. We also search by "date" to pull in ordinary
# (non-viral) videos. Remove "date" if you want to save quota.
SEARCH_ORDERS = ["relevance", "date"]
RELEVANCE_LANGUAGE = "en"          # English titles only, so text features work
REGION_CODE = None                 # e.g. "IN" or "US"; None = worldwide
PUBLISHED_AFTER = None             # e.g. "2023-01-01T00:00:00Z"; None = any date
# Skip videos younger than this: their views have not settled yet (Reddy, 19 Dec 2026).
MIN_VIDEO_AGE_DAYS = 30

# --- Quota -----------------------------------------------------------------
# Default free quota is 10,000 units/day. search.list = 100 units per page;
# videos.list and channels.list = 1 unit per call of up to 50 ids.
DAILY_QUOTA = 10_000
QUOTA_SAFETY_MARGIN = 300          # stop searching before we hit the wall

# --- Channel uploads (Phase 1b) --------------------------------------------
# Pull recent uploads from every channel found by the keyword search.
# Costs ~2 units per 50 videos (playlistItems.list + videos.list), so it is
# far cheaper than search. Channels are done in order of how many of their
# videos the keyword search found (most AI-focused first).
MAX_UPLOADS_PER_CHANNEL = 200      # most recent N uploads per channel
CHANNEL_MIN_SEARCH_HITS = 1        # raise to 2 to keep only channels seen twice

# --- Extra keywords (second collection, 30 Dec 2026) -------------------------
# Used to find NEW channels; their uploads are then pulled by collect_channels.py.
EXTRA_KEYWORDS = [
    "AI agents tutorial", "Claude Code tutorial", "RAG tutorial", "LangChain tutorial",
    "data science full course", "AI engineer roadmap", "MCP server tutorial", "vibe coding",
    "n8n AI automation", "PyTorch tutorial", "Hugging Face tutorial", "AI coding tools",
    "build AI app", "local LLM", "AI for students",
]
