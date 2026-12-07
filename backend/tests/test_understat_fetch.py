import json
from pathlib import Path


import pytest
import os
import time
from backend.ingest.polite_fetcher import PoliteFetcher


class FakeResponse:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


def must_be_json(text):
    json.loads(text)   # raises on anything that isn't valid JSON


class FakeSession:
    """Stands in for the internet: records which addresses were requested."""

    def __init__(self, pages):
        self.pages = pages
        self.calls = []
        self.headers_seen = []

    def get(self, url, **kwargs):
        self.calls.append(url)
        self.headers_seen.append(kwargs.get("headers"))
        return FakeResponse(self.pages[url])

def test_second_fetch_of_same_url_comes_from_cache(tmp_path: Path):
    session = FakeSession({"u1": "<html>one</html>"})
    fetcher = PoliteFetcher(tmp_path, 3.0, session=session)

    first = fetcher.get("u1")
    second = fetcher.get("u1")

    assert first == "<html>one</html>"
    assert second == "<html>one</html>"
    assert session.calls == ["u1"]


def test_uncached_requests_are_spaced_by_the_minimum_interval(tmp_path: Path):
    sleeps = []
    session = FakeSession({"a": "A", "b": "B"})
    fetcher = PoliteFetcher(
        tmp_path, 3.0, session=session, sleep=sleeps.append, clock=lambda: 100.0
    )

    fetcher.get("a")
    assert sleeps == []

    fetcher.get("b")
    assert sleeps == [3.0]


def test_cached_pages_do_not_trigger_a_wait(tmp_path: Path):
    sleeps = []
    session = FakeSession({"a": "A"})
    fetcher = PoliteFetcher(
        tmp_path, 3.0, session=session, sleep=sleeps.append, clock=lambda: 100.0
    )

    fetcher.get("a")
    fetcher.get("a")

    assert sleeps == []  



def test_expired_cache_entry_is_downloaded_again(tmp_path: Path):
    session = FakeSession({"u1": "<html>one</html>"})
    fetcher = PoliteFetcher(tmp_path, 0, session=session, sleep=lambda seconds: None)

    fetcher.get("u1")
    cached_file = next(tmp_path.glob("*.html"))
    two_days_ago = time.time() - 2 * 24 * 3600
    os.utime(cached_file, (two_days_ago, two_days_ago))

    fetcher.get("u1", max_age_seconds=3600)

    assert session.calls == ["u1", "u1"]

def test_fresh_cache_entry_is_not_downloaded_again(tmp_path):
    session= FakeSession({"u1": "<html>one</html>"})
    fetcher=PoliteFetcher(tmp_path, 0, session=session, sleep=lambda seconds: None)

    fetcher.get("u1")
    cached_file=next(tmp_path.glob("*.html"))
    less_than_one_hour_ago=time.time() - 3400
    os.utime(cached_file, (less_than_one_hour_ago, less_than_one_hour_ago))

    fetcher.get("u1", max_age_seconds=3600)
    assert session.calls==["u1"]


def test_every_real_request_sends_the_xhr_header(tmp_path):
    session = FakeSession({"u1": "A"})
    fetcher = PoliteFetcher(tmp_path, 0, session=session)

    fetcher.get("u1")

    assert session.headers_seen == [{"X-Requested-With": "XMLHttpRequest"}]

    

def test_bad_response_not_cached(tmp_path):
    session = FakeSession({"u1": "<html>We will come back soon</html>"})
    fetcher = PoliteFetcher(tmp_path, 0, session=session)
 
    with pytest.raises(ValueError):
        fetcher.get("u1", validate=must_be_json)

    assert not any(tmp_path.glob("*.html"))


def test_good_response_is_cached(tmp_path):
    session = FakeSession({"u1": '{"ok": true}'})
    fetcher = PoliteFetcher(tmp_path, 0, session=session)

    result = fetcher.get("u1", validate=must_be_json)

    assert result=='{"ok": true}'
    assert any(tmp_path.glob("*.html"))

def test_failure_keeps_the_old_copy(tmp_path):
    session = FakeSession({"u1": '{"ok": true}'})
    session2 = FakeSession({"u1": "<html>We will come back soon</html>"})
    fetcher = PoliteFetcher(tmp_path, 0, session=session)
    
    fetcher.get("u1", validate=must_be_json)
    cached_file = next(tmp_path.glob("*.html"))
    
    two_days_ago = time.time() - 2 * 24 * 3600
    os.utime(cached_file, (two_days_ago, two_days_ago))
    
    fetcher = PoliteFetcher(tmp_path, 0, session=session2)

    with pytest.raises(ValueError):
        fetcher.get("u1", max_age_seconds=3600, validate=must_be_json)
    assert cached_file.read_text(encoding="utf-8") == '{"ok": true}'