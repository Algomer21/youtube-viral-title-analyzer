"""Phase 1b: collect recent uploads from every channel the keyword search found.

Why: search costs 100 units per 50 videos, but a channel's upload list costs
1 unit per 50 (+1 for details). This gives far more videos, AND each channel's
normal performance, so later we can ask "viral compared with this channel's
usual video?".

Usage:
    python scripts/collect_channels.py            # run (resumes if stopped)
    python scripts/collect_channels.py --summary  # progress only

Videos found this way get search_keyword = 'channel_uploads' (a video the
keyword search already found keeps its keyword). Many of these uploads will
not be about AI; Phase 2 filters titles by topic.
"""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from scripts.collect_data import UPSERT, QuotaExceeded, YouTubeClient, age_cutoff, to_row  # noqa: E402
from scripts.db import connect  # noqa: E402

SOURCE = "channel_uploads"


def seed_channels(conn, client, min_hits):
    """Add channels from the keyword search to channel_progress, with their uploads playlist."""
    rows = conn.execute(
        """SELECT channel_id FROM videos WHERE search_keyword != ?
           GROUP BY channel_id HAVING COUNT(*) >= ?""", (SOURCE, min_hits)).fetchall()
    known = {r[0] for r in conn.execute("SELECT channel_id FROM channel_progress")}
    new = sorted({r[0] for r in rows} - known)
    if not new:
        return
    info = client.channel_info(new)
    for cid in new:
        uploads, _ = info.get(cid, (None, None))
        # Deleted/terminated channels come back empty -> mark finished.
        conn.execute("INSERT INTO channel_progress (channel_id, uploads_playlist, finished) VALUES (?, ?, ?)",
                     (cid, uploads, int(uploads is None)))
    conn.commit()
    print(f"Added {len(new)} channels to the queue ({client.units_used} units so far)")


def collect_channels(conn, client, max_per_channel=None, min_hits=None, budget=None):
    max_per_channel = max_per_channel or config.MAX_UPLOADS_PER_CHANNEL
    min_hits = min_hits or config.CHANNEL_MIN_SEARCH_HITS
    budget = budget if budget is not None else config.DAILY_QUOTA - config.QUOTA_SAFETY_MARGIN
    seed_channels(conn, client, min_hits)

    # Most AI-focused channels first: those the keyword search hit most often.
    queue = conn.execute(
        """SELECT p.* FROM channel_progress p
           JOIN (SELECT channel_id, COUNT(*) hits, MAX(subscriber_count) subs FROM videos
                 WHERE search_keyword != ? GROUP BY channel_id) h USING (channel_id)
           WHERE p.finished = 0 ORDER BY h.hits DESC, h.subs DESC""", (SOURCE,)).fetchall()
    print(f"{len(queue)} channels left to fetch")

    for n, ch in enumerate(queue, 1):
        cid, fetched, token = ch["channel_id"], ch["videos_fetched"], ch["next_page_token"]
        subs = conn.execute("SELECT MAX(subscriber_count) FROM videos WHERE channel_id=?", (cid,)).fetchone()[0]
        while True:
            if client.units_used + 3 > budget:
                print(f"\nStopping: quota budget reached ({client.units_used} units). Run again after the reset to continue.")
                return False
            ids, token = client.playlist_video_ids(ch["uploads_playlist"], token)
            ids = ids[: max_per_channel - fetched]
            cutoff = age_cutoff()
            items = [it for it in (client.video_details(ids) if ids else [])
                     if not cutoff or it["snippet"]["publishedAt"] <= cutoff]
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            conn.executemany(UPSERT, [to_row(it, {cid: subs}, SOURCE, now) for it in items])
            fetched += len(ids)  # counts only videos old enough to keep
            finished = int(token is None or fetched >= max_per_channel)
            conn.execute("UPDATE channel_progress SET videos_fetched=?, next_page_token=?, finished=? WHERE channel_id=?",
                         (fetched, token, finished, cid))
            conn.commit()
            if finished:
                break
        if n % 25 == 0:
            total = conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
            print(f"  {n}/{len(queue)} channels done, {total:,} videos in DB, {client.units_used} units used")
    return True


def summary(conn):
    r = conn.execute("SELECT COUNT(*) n, SUM(finished) done, SUM(videos_fetched) v FROM channel_progress").fetchone()
    total = conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
    print(f"Channels: {r['done'] or 0}/{r['n']} finished, {r['v'] or 0:,} uploads fetched. Videos in DB: {total:,}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--budget", type=int, default=None, help="max quota units to use this run")
    args = parser.parse_args()
    conn = connect()
    if args.summary:
        summary(conn)
        return
    client = YouTubeClient(config.API_KEY)
    try:
        if collect_channels(conn, client, budget=args.budget):
            print("\nAll channels finished.")
    except QuotaExceeded:
        print(f"\nYouTube says the daily quota is used up ({client.units_used} units this run). Progress is saved.")
    summary(conn)


if __name__ == "__main__":
    main()
