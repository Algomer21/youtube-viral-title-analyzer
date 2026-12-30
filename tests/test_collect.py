"""Offline test of Phase 1: fakes the YouTube API, so it needs no key or internet.
Run: python -m pytest tests/  (or python tests/test_collect.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import collect_data as cd  # noqa: E402
from scripts.db import connect  # noqa: E402


class FakeResp:
    def __init__(self, status, payload):
        self.status_code, self._p, self.text = status, payload, str(payload)

    def json(self):
        return self._p


class FakeSession:
    """Two search pages per query (ids v0-v49 then v50-v59), then no more pages."""
    def __init__(self, quota_after=None):
        self.calls, self.quota_after = 0, quota_after

    def get(self, url, params, timeout):
        self.calls += 1
        if self.quota_after is not None and self.calls > self.quota_after:
            return FakeResp(403, {"error": {"errors": [{"reason": "quotaExceeded"}]}})
        ep = url.rsplit("/", 1)[1]
        if ep == "search":
            if params.get("pageToken") == "p2":
                return FakeResp(200, {"items": [{"id": {"videoId": f"v{i}"}} for i in range(50, 60)]})
            return FakeResp(200, {"items": [{"id": {"videoId": f"v{i}"}} for i in range(50)], "nextPageToken": "p2"})
        if ep == "videos":
            items = []
            for vid in params["id"].split(","):
                n = int(vid[1:])
                stats = {"viewCount": str(n * 1000), "commentCount": "3"}
                if n % 2 == 0:
                    stats["likeCount"] = str(n)  # odd videos hide likes
                items.append({"id": vid, "snippet": {"title": f"Title {n}", "channelId": f"c{n % 3}",
                              "channelTitle": f"Chan {n % 3}", "publishedAt": "2025-01-01T00:00:00Z",
                              "tags": ["ai", "ml"]},
                              "statistics": stats, "contentDetails": {"duration": "PT10M5S"}})
            return FakeResp(200, {"items": items})
        if ep == "channels":
            return FakeResp(200, {"items": [
                {"id": c, "statistics": {"subscriberCount": "5000"} if c != "c2" else {"hiddenSubscriberCount": True}}
                for c in params["id"].split(",")]})


def test_collect_and_resume(tmp_path):
    conn = connect(tmp_path / "t.db")
    client = cd.YouTubeClient("fake", FakeSession())
    assert cd.collect(conn, client, keywords=["k1", "k2"], orders=["relevance"], max_pages=3)
    # Same fake ids for both keywords -> 60 unique videos, first keyword kept.
    assert conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0] == 60
    r = conn.execute("SELECT * FROM videos WHERE video_id='v4'").fetchone()
    assert (r["view_count"], r["like_count"], r["subscriber_count"], r["tags"], r["search_keyword"]) == (4000, 4, 5000, "ai,ml", "k1")
    assert conn.execute("SELECT like_count FROM videos WHERE video_id='v3'").fetchone()[0] is None
    assert conn.execute("SELECT subscriber_count FROM videos WHERE video_id='v2'").fetchone()[0] is None
    assert conn.execute("SELECT COUNT(*) FROM search_progress WHERE finished=1").fetchone()[0] == 2
    # 4 searches x 100 + details/channels calls
    assert client.units_used > 400


def test_budget_stop_then_resume(tmp_path):
    conn = connect(tmp_path / "t.db")
    client = cd.YouTubeClient("fake", FakeSession())
    assert not cd.collect(conn, client, keywords=["k1", "k2"], orders=["relevance"], max_pages=3, budget=250)
    p = conn.execute("SELECT pages_done, finished FROM search_progress WHERE keyword='k1'").fetchone()
    assert tuple(p) == (2, 1)
    # Next day: new client, full budget -> only k2 left.
    client2 = cd.YouTubeClient("fake", FakeSession())
    assert cd.collect(conn, client2, keywords=["k1", "k2"], orders=["relevance"], max_pages=3, budget=10_000)
    assert conn.execute("SELECT COUNT(*) FROM search_progress WHERE finished=1").fetchone()[0] == 2


def test_quota_error_raises(tmp_path):
    conn = connect(tmp_path / "t.db")
    client = cd.YouTubeClient("fake", FakeSession(quota_after=1))
    try:
        cd.collect(conn, client, keywords=["k1"], orders=["relevance"], max_pages=3)
        raise AssertionError("expected QuotaExceeded")
    except cd.QuotaExceeded:
        pass


class YoungSession(FakeSession):
    """Same as FakeSession, but even-numbered videos were uploaded today."""
    def get(self, url, params, timeout):
        resp = super().get(url, params, timeout)
        if url.endswith("/videos"):
            from datetime import datetime, timezone
            today = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            for it in resp._p["items"]:
                if int(it["id"][1:]) % 2 == 0:
                    it["snippet"]["publishedAt"] = today
        return resp


def test_skips_young_videos(tmp_path):
    conn = connect(tmp_path / "t.db")
    session = YoungSession()
    client = cd.YouTubeClient("fake", session)
    cd.collect(conn, client, keywords=["k1"], orders=["relevance"], max_pages=3)
    assert conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0] == 30  # only the 30 old (odd) videos


if __name__ == "__main__":
    import tempfile
    for fn in (test_collect_and_resume, test_budget_stop_then_resume, test_quota_error_raises, test_skips_young_videos):
        with tempfile.TemporaryDirectory() as d:
            fn(Path(d))
        print("passed:", fn.__name__)
