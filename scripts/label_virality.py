"""Phase 2: clean the data and give every video a fair virality score.

Problem: raw views mostly measure channel size, format (Shorts vs long) and age,
not the title. A title cannot make a 1k-subscriber channel look like a
1M-subscriber channel. So we compare each video with ITS OWN channel:

    performance = log10(views) - median log10(views) of the same channel and format
                  - b * (log10(age) - median log10(age) of the same channel and format)

performance = +1.0 means "10x more views than this channel's typical video".
The age term removes the small extra views older videos have had time to collect
(b is fitted from the data). The top 10% by performance are labelled viral.

Output: data/labelled.parquet
"""
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

OUT = config.ROOT / "data" / "labelled.parquet"
REFERENCE_DATE = pd.Timestamp("2026-12-20", tz="UTC")   # day the stats were collected
MIN_VIDEOS_PER_GROUP = 20      # need enough videos to know a channel's "typical"
SHORT_MAX_SECONDS = 180        # YouTube Shorts can be up to 3 minutes
VIRAL_QUANTILE = 0.90

# Titles must be about AI / ML / data / programming to stay in the study.
TOPIC_PATTERN = re.compile(
    r"\b(ai|a\.i\.|artificial intelligence|machine learning|ml|deep learning|neural|llms?|gpt|chatgpt|"
    r"openai|claude|gemini|copilot|midjourney|generative|genai|prompt|agents?|agentic|rag|transformers?|"
    r"nlp|computer vision|data scien\w*|python|pytorch|tensorflow|keras|scikit|pandas|numpy|"
    r"model|models|fine[- ]?tun\w*|embedding\w*|chatbots?|automation|langchain|hugging ?face|"
    r"algorithm\w*|regression|classification|cnn|rnn|lstm|diffusion|mcp|vibe coding|coding|programming)\b",
    re.IGNORECASE,
)


def iso_seconds(d):
    if not isinstance(d, str):
        return np.nan
    m = re.match(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", d)
    if not m:
        return np.nan
    days, h, mi, s = (int(x or 0) for x in m.groups())
    return days * 86400 + h * 3600 + mi * 60 + s


def mostly_latin(title):
    letters = [ch for ch in title if ch.isalpha()]
    return bool(letters) and sum(ch.isascii() for ch in letters) / len(letters) >= 0.9


def load_clean(db_path=None):
    conn = sqlite3.connect(db_path or config.DB_PATH)
    df = pd.read_sql("SELECT * FROM videos", conn)
    steps = [("all videos", len(df))]

    df = df.dropna(subset=["title", "view_count", "duration", "published_at"])
    df["seconds"] = df["duration"].map(iso_seconds)
    df = df[df["seconds"] > 0]
    df["age_days"] = (REFERENCE_DATE - pd.to_datetime(df["published_at"])).dt.days
    df = df[df["age_days"] >= 30]
    steps.append(("has stats, 30+ days old", len(df)))

    df = df[df["title"].map(mostly_latin)]
    steps.append(("English / Latin-script title", len(df)))

    df = df[df["title"].str.contains(TOPIC_PATTERN)]
    steps.append(("title is about AI / ML / coding", len(df)))

    df = df.drop_duplicates(subset=["title"], keep=False)  # reposted titles confuse the model
    steps.append(("unique titles", len(df)))

    df["format"] = np.where(df["seconds"] <= SHORT_MAX_SECONDS, "short", "long")
    size = df.groupby(["channel_id", "format"])["video_id"].transform("size")
    df = df[size >= MIN_VIDEOS_PER_GROUP].copy()
    steps.append((f"channel+format has {MIN_VIDEOS_PER_GROUP}+ videos", len(df)))
    return df, steps


def add_labels(df):
    df["log_views"] = np.log10(df["view_count"] + 1)
    df["log_age"] = np.log10(df["age_days"])
    grp = df.groupby(["channel_id", "format"])
    df["rel_views"] = df["log_views"] - grp["log_views"].transform("median")
    df["rel_age"] = df["log_age"] - grp["log_age"].transform("median")
    b = np.polyfit(df["rel_age"], df["rel_views"], 1)[0]   # extra log-views per log-age
    df["performance"] = df["rel_views"] - b * df["rel_age"]
    threshold = df["performance"].quantile(VIRAL_QUANTILE)
    df["viral"] = (df["performance"] >= threshold).astype(int)
    return df, b, threshold


def main():
    df, steps = load_clean()
    df, b, threshold = add_labels(df)
    cols = ["video_id", "title", "channel_id", "channel_title", "format", "seconds", "age_days",
            "view_count", "subscriber_count", "tags", "search_keyword", "log_views",
            "rel_views", "performance", "viral"]
    df[cols].to_parquet(OUT, index=False)

    print("Cleaning funnel:")
    for name, n in steps:
        print(f"  {n:>8,}  {name}")
    print(f"\nAge correction b = {b:.3f} (doubling age adds {10 ** (b * np.log10(2)) - 1:.0%} views within a channel)")
    print(f"Viral threshold: performance >= {threshold:.2f} "
          f"(= {10 ** threshold:.1f}x the channel's typical views)")
    print(f"Videos: {len(df):,} from {df.channel_id.nunique():,} channels; viral: {df.viral.sum():,}")
    print(df.groupby("format").agg(videos=("viral", "size"), viral_rate=("viral", "mean")))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
