"""Phase 1: collect AI-education video metadata from the YouTube Data API v3.

Usage:
    python scripts/collect_data.py            # collect (resumes if stopped)
    python scripts/collect_data.py --summary  # show what is in the database

Flow for each keyword and search order:
    search.list (100 units/page) -> video ids
    videos.list (1 unit per 50 ids) -> title, stats, duration, tags
    channels.list (1 unit per 50 ids) -> subscriber counts
"""
import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from scripts.db import connect  # noqa: E402

API_URL = "https://www.googleapis.com/youtube/v3"
COST = {"search": 100, "videos": 1, "channels": 1, "playlistItems": 1}


def age_cutoff():
    """Newest upload time we keep (ISO string), or None if no minimum age."""
    days = getattr(config, "MIN_VIDEO_AGE_DAYS", 0)
    if not days:
        return None
    return (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


class QuotaExceeded(Exception):
    pass


class YouTubeClient:
    def __init__(self, api_key, session=None):
        if not api_key:
            sys.exit("No API key. Copy .env.example to .env and set YOUTUBE_API_KEY.")
        self.api_key = api_key
        self.session = session or requests.Session()
        self.units_used = 0

    def _get(self, endpoint, params):
        params = {**params, "key": self.api_key}
        for attempt in range(3):
            resp = self.session.get(f"{API_URL}/{endpoint}", params=params, timeout=30)
            if resp.status_code == 200:
                self.units_used += COST[endpoint]
                return resp.json()
            reason = ""
            try:
                reason = resp.json()["error"]["errors"][0]["reason"]
            except (ValueError, KeyError, IndexError):
                pass
            if reason in ("quotaExceeded", "dailyLimitExceeded"):
                raise QuotaExceeded(reason)
            if resp.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"{endpoint} failed ({resp.status_code} {reason}): {resp.text[:300]}")
        raise RuntimeError(f"{endpoint} kept failing with server errors")

    def search(self, keyword, order, page_token=None):
        params = {
            "part": "id", "q": keyword, "type": "video", "maxResults": 50,
            "order": order, "relevanceLanguage": config.RELEVANCE_LANGUAGE,
        }
        if page_token:
            params["pageToken"] = page_token
        if config.REGION_CODE:
            params["regionCode"] = config.REGION_CODE
        if config.PUBLISHED_AFTER:
            params["publishedAfter"] = config.PUBLISHED_AFTER
        if age_cutoff():
            params["publishedBefore"] = age_cutoff()   # skip videos younger than MIN_VIDEO_AGE_DAYS
        data = self._get("search", params)
        ids = [item["id"]["videoId"] for item in data.get("items", []) if "videoId" in item.get("id", {})]
        return ids, data.get("nextPageToken")

    def video_details(self, ids):
        out = []
        for i in range(0, len(ids), 50):
            data = self._get("videos", {
                "part": "snippet,statistics,contentDetails", "id": ",".join(ids[i:i + 50]),
            })
            out.extend(data.get("items", []))
        return out

    def channel_info(self, channel_ids):
        """Return {channel_id: (uploads_playlist_id, subscriber_count)}."""
        info = {}
        for i in range(0, len(channel_ids), 50):
            data = self._get("channels", {"part": "statistics,contentDetails", "id": ",".join(channel_ids[i:i + 50])})
            for item in data.get("items", []):
                stats = item.get("statistics", {})
                subs = None if stats.get("hiddenSubscriberCount") else _int(stats.get("subscriberCount"))
                uploads = item.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
                info[item["id"]] = (uploads, subs)
        return info

    def playlist_video_ids(self, playlist_id, page_token=None):
        data = self._get("playlistItems", {
            "part": "contentDetails", "playlistId": playlist_id, "maxResults": 50,
            **({"pageToken": page_token} if page_token else {}),
        })
        cutoff = age_cutoff()
        # videoPublishedAt lets us skip young videos before paying for their details.
        ids = [it["contentDetails"]["videoId"] for it in data.get("items", [])
               if not cutoff or (it["contentDetails"].get("videoPublishedAt") or "") <= cutoff]
        return ids, data.get("nextPageToken")

    def subscriber_counts(self, channel_ids):
        counts = {}
        for i in range(0, len(channel_ids), 50):
            data = self._get("channels", {"part": "statistics", "id": ",".join(channel_ids[i:i + 50])})
            for item in data.get("items", []):
                stats = item.get("statistics", {})
                # Channels can hide their subscriber count -> store NULL.
                counts[item["id"]] = None if stats.get("hiddenSubscriberCount") else _int(stats.get("subscriberCount"))
        return counts


def _int(value):
    return int(value) if value is not None else None


def to_row(item, subs, keyword, now):
    snip, stats = item.get("snippet", {}), item.get("statistics", {})
    return {
        "video_id": item["id"],
        "title": snip.get("title"),
        "channel_id": snip.get("channelId"),
        "channel_title": snip.get("channelTitle"),
        "view_count": _int(stats.get("viewCount")),
        "like_count": _int(stats.get("likeCount")),          # NULL if likes hidden
        "comment_count": _int(stats.get("commentCount")),    # NULL if comments off
        "subscriber_count": subs.get(snip.get("channelId")),
        "published_at": snip.get("publishedAt"),
        "duration": item.get("contentDetails", {}).get("duration"),
        "tags": ",".join(snip.get("tags", [])),
        "search_keyword": keyword,
        "collected_at": now,
    }


UPSERT = """
INSERT INTO videos VALUES (:video_id, :title, :channel_id, :channel_title, :view_count,
    :like_count, :comment_count, :subscriber_count, :published_at, :duration, :tags,
    :search_keyword, :collected_at)
ON CONFLICT(video_id) DO UPDATE SET
    view_count = excluded.view_count, like_count = excluded.like_count,
    comment_count = excluded.comment_count, subscriber_count = excluded.subscriber_count,
    collected_at = excluded.collected_at
"""
# Note: search_keyword keeps the FIRST keyword that found the video.


def save_page(conn, client, keyword, ids, sub_cache):
    """Fetch details for one page of search results and store them. Returns rows saved."""
    cutoff = age_cutoff()
    items = [i for i in client.video_details(ids) if not cutoff or i["snippet"]["publishedAt"] <= cutoff]
    new_channels = sorted({i["snippet"]["channelId"] for i in items} - sub_cache.keys())
    sub_cache.update(client.subscriber_counts(new_channels))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [to_row(item, sub_cache, keyword, now) for item in items]
    conn.executemany(UPSERT, rows)
    return len(rows)


def collect(conn, client, keywords=None, orders=None, max_pages=None, budget=None):
    keywords = keywords or config.KEYWORDS
    orders = orders or config.SEARCH_ORDERS
    max_pages = max_pages or config.MAX_PAGES_PER_KEYWORD
    budget = budget if budget is not None else config.DAILY_QUOTA - config.QUOTA_SAFETY_MARGIN
    sub_cache = {}

    for keyword in keywords:
        conn.execute("INSERT OR IGNORE INTO keywords (keyword) VALUES (?)", (keyword,))
        for order in orders:
            conn.execute("INSERT OR IGNORE INTO search_progress (keyword, search_order) VALUES (?, ?)", (keyword, order))
            prog = conn.execute("SELECT * FROM search_progress WHERE keyword=? AND search_order=?", (keyword, order)).fetchone()
            pages_done, token = prog["pages_done"], prog["next_page_token"]
            if prog["finished"]:
                continue
            while pages_done < max_pages:
                # One page costs ~100 (search) + ~2 (details) units.
                if client.units_used + COST["search"] + 5 > budget:
                    print(f"\nStopping: quota budget reached ({client.units_used} units). Run again tomorrow to continue.")
                    return False
                ids, token = client.search(keyword, order, token)
                saved = save_page(conn, client, keyword, ids, sub_cache) if ids else 0
                pages_done += 1
                finished = int(token is None or pages_done >= max_pages)
                conn.execute(
                    "UPDATE search_progress SET pages_done=?, next_page_token=?, finished=? WHERE keyword=? AND search_order=?",
                    (pages_done, token, finished, keyword, order),
                )
                found = conn.execute("SELECT COUNT(*) FROM videos WHERE search_keyword=?", (keyword,)).fetchone()[0]
                conn.execute(
                    "UPDATE keywords SET videos_found=?, last_run=? WHERE keyword=?",
                    (found, datetime.now(timezone.utc).isoformat(timespec="seconds"), keyword),
                )
                conn.commit()  # commit every page so nothing is lost if we stop
                print(f"  {keyword!r} [{order}] page {pages_done}: {saved} videos  (units used: {client.units_used})")
                if finished:
                    break
    return True


def summary(conn):
    total = conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
    print(f"Videos in database: {total}")
    for r in conn.execute("SELECT keyword, videos_found, last_run FROM keywords ORDER BY videos_found DESC"):
        print(f"  {r['videos_found']:>5}  {r['keyword']}  (last run {r['last_run']})")
    left = conn.execute("SELECT COUNT(*) FROM search_progress WHERE finished=0").fetchone()[0]
    print(f"Unfinished searches: {left}")
    if total:
        r = conn.execute("SELECT MIN(view_count) lo, MAX(view_count) hi, AVG(view_count) avg FROM videos").fetchone()
        print(f"Views: min {r['lo']:,}  max {r['hi']:,}  mean {r['avg']:,.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", action="store_true", help="only print what is already collected")
    parser.add_argument("--extra", action="store_true", help="search config.EXTRA_KEYWORDS (relevance, 2 pages)")
    parser.add_argument("--budget", type=int, default=None, help="max quota units for this run")
    args = parser.parse_args()

    conn = connect()
    if args.summary:
        summary(conn)
        return
    client = YouTubeClient(config.API_KEY)
    try:
        if args.extra:
            done = collect(conn, client, keywords=config.EXTRA_KEYWORDS, orders=["relevance"], max_pages=2, budget=args.budget)
        else:
            done = collect(conn, client, budget=args.budget)
        print("\nAll searches finished." if done else "")
    except QuotaExceeded:
        print(f"\nYouTube says the daily quota is used up ({client.units_used} units this run). Progress is saved; run again after the quota resets (midnight Pacific time).")
    summary(conn)


if __name__ == "__main__":
    main()
