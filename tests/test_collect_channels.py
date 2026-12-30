"""Offline test for Phase 1b (channel uploads). No key or internet needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import collect_channels as cc  # noqa: E402
from scripts import collect_data as cd  # noqa: E402
from scripts.db import connect  # noqa: E402
from tests.test_collect import FakeResp, FakeSession  # noqa: E402


class ChannelSession(FakeSession):
    """Each channel cX has 120 uploads: ids cX_u0..cX_u119, 50 per page."""
    def get(self, url, params, timeout):
        ep = url.rsplit("/", 1)[1]
        if ep == "channels" and "contentDetails" in params["part"]:
            self.calls += 1
            return FakeResp(200, {"items": [{"id": c, "statistics": {"subscriberCount": "100"},
                                             "contentDetails": {"relatedPlaylists": {"uploads": "UU" + c}}}
                                            for c in params["id"].split(",")]})
        if ep == "playlistItems":
            self.calls += 1
            start = int(params.get("pageToken", 0))
            ch = params["playlistId"][2:]
            ids = [f"{ch}_u{i}" for i in range(start, min(start + 50, 120))]
            nxt = str(start + 50) if start + 50 < 120 else None
            return FakeResp(200, {"items": [{"contentDetails": {"videoId": v}} for v in ids],
                                  **({"nextPageToken": nxt} if nxt else {})})
        if ep == "videos" and "_u" in params["id"]:
            self.calls += 1
            return FakeResp(200, {"items": [{"id": v, "snippet": {"title": v, "channelId": v.split("_")[0],
                                   "channelTitle": "x", "publishedAt": "2025-01-01T00:00:00Z"},
                                   "statistics": {"viewCount": "10"}, "contentDetails": {"duration": "PT5M"}}
                                  for v in params["id"].split(",")]})
        return super().get(url, params, timeout)


def seeded(tmp_path):
    conn = connect(tmp_path / "t.db")
    cd.collect(conn, cd.YouTubeClient("fake", FakeSession()), keywords=["k"], orders=["relevance"], max_pages=1)
    return conn  # 50 videos from channels c0, c1, c2


def test_fetch_capped_uploads(tmp_path):
    conn = seeded(tmp_path)
    client = cd.YouTubeClient("fake", ChannelSession())
    assert cc.collect_channels(conn, client, max_per_channel=100, min_hits=1, budget=10_000)
    for c in ("c0", "c1", "c2"):
        n = conn.execute("SELECT COUNT(*) FROM videos WHERE channel_id=? AND search_keyword='channel_uploads'", (c,)).fetchone()[0]
        assert n == 100, (c, n)
    # Search videos keep their keyword; channel videos get the channel's subscriber count.
    assert conn.execute("SELECT search_keyword FROM videos WHERE video_id='v0'").fetchone()[0] == "k"
    assert conn.execute("SELECT subscriber_count FROM videos WHERE video_id='c0_u5'").fetchone()[0] == 5000


def test_resume_after_budget(tmp_path):
    conn = seeded(tmp_path)
    assert not cc.collect_channels(conn, cd.YouTubeClient("fake", ChannelSession()), max_per_channel=500, min_hits=1, budget=8)
    done_before = conn.execute("SELECT SUM(finished) FROM channel_progress").fetchone()[0]
    assert cc.collect_channels(conn, cd.YouTubeClient("fake", ChannelSession()), max_per_channel=500, min_hits=1, budget=10_000)
    assert done_before < 3
    assert conn.execute("SELECT COUNT(*) FROM videos WHERE search_keyword='channel_uploads'").fetchone()[0] == 360


if __name__ == "__main__":
    import tempfile
    for fn in (test_fetch_capped_uploads, test_resume_after_budget):
        with tempfile.TemporaryDirectory() as d:
            fn(Path(d))
        print("passed:", fn.__name__)
