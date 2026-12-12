"""Riot crawler: routing, rate limiting, retries, filters and resumable SQLite storage."""

from __future__ import annotations

import random

import httpx
import pytest

import numpy as np

from tft_rl.config import CrawlConfig
from tft_rl.data_pipeline.cdragon_scraper import build_synthetic_patch_data
from tft_rl.data_pipeline.dataset import load_lobbies, match_to_lobby
from tft_rl.data_pipeline.riot_crawler import (
    RiotAuthError,
    RiotClient,
    RiotCrawler,
    TokenBucket,
    match_passes_filter,
)
from tft_rl.data_pipeline.riot_crawler import MatchStore


def _fake_match(idx: int, patch, queue: int = 1100, set_number: int | None = None) -> dict:
    rng = random.Random(idx)
    placements = rng.sample(range(1, 9), 8)
    item_names = [it.api_name for it in patch.items]
    aug_names = [a.api_name for a in patch.augments]
    return {
        "metadata": {"match_id": f"VN2_{idx}"},
        "info": {
            "queue_id": queue,
            "tft_set_number": set_number if set_number is not None else patch.set_number,
            "game_version": "Linux Version 17.1.1 (build 1) <Releases/17.1>",
            "participants": [
                {
                    "placement": pl,
                    "level": rng.randint(5, 9),
                    "units": [
                        {"character_id": c.api_name, "tier": rng.randint(1, 3),
                         "itemNames": rng.sample(item_names, rng.randint(0, 3))}
                        for c in rng.sample(patch.champions, rng.randint(2, 9))
                    ],
                    "augments": rng.sample(aug_names, 3),
                }
                for pl in placements
            ],
        },
    }


def test_token_bucket_blocks_when_window_is_full() -> None:
    now = [0.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    bucket = TokenBucket([(18, 1.0), (95, 120.0)], clock=lambda: now[0], sleep=sleep)
    for _ in range(18):
        bucket.acquire()
    assert slept == []
    bucket.acquire()                                   # 19th request inside one second
    assert slept and slept[0] == pytest.approx(1.01, abs=1e-6)
    for _ in range(200):
        bucket.acquire()
    assert now[0] >= 120.0                             # 2-minute budget also enforced


def test_match_filter() -> None:
    patch = build_synthetic_patch_data()
    ok = _fake_match(1, patch)["info"]
    assert match_passes_filter({"info": ok}, patch.set_number, None)
    assert not match_passes_filter({"info": {**ok, "queue_id": 1160}}, patch.set_number, None)
    assert not match_passes_filter({"info": {**ok, "tft_set_number": 3}}, patch.set_number, None)
    assert not match_passes_filter({"info": {**ok, "participants": ok["participants"][:7]}}, patch.set_number, None)
    assert match_passes_filter({"info": ok}, patch.set_number, "<Releases/17.1>")
    assert not match_passes_filter({"info": ok}, patch.set_number, "<Releases/16.9>")


def test_crawl_end_to_end_with_mock_transport(tmp_path) -> None:
    patch = build_synthetic_patch_data()
    state = {"hit_429": False, "hit_500": False}
    seen_headers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("X-Riot-Token", ""))
        path = request.url.path
        host = request.url.host
        if path == "/tft/league/v1/challenger":
            assert host.startswith("vn2")
            return httpx.Response(200, json={"entries": [{"puuid": "p1"}, {"summonerId": "s2"}]})
        if path == "/tft/summoner/v1/summoners/s2":
            return httpx.Response(200, json={"puuid": "p2"})
        if path.startswith("/tft/match/v1/matches/by-puuid/"):
            assert host.startswith("sea")
            ids = ["VN2_1", "VN2_2", "VN2_3"] if path.endswith("p1/ids") else ["VN2_2", "VN2_4"]
            return httpx.Response(200, json=ids)
        if path == "/tft/match/v1/matches/VN2_1":
            return httpx.Response(200, json=_fake_match(1, patch))
        if path == "/tft/match/v1/matches/VN2_2":
            if not state["hit_429"]:
                state["hit_429"] = True
                return httpx.Response(429, headers={"Retry-After": "3"}, json={})
            return httpx.Response(200, json=_fake_match(2, patch, queue=1160))       # Double Up -> skipped
        if path == "/tft/match/v1/matches/VN2_3":
            if not state["hit_500"]:
                state["hit_500"] = True
                return httpx.Response(503, json={})
            return httpx.Response(200, json=_fake_match(3, patch, set_number=3))      # old set -> skipped
        return httpx.Response(404, json={})

    slept: list[float] = []
    cfg = CrawlConfig(tiers=["challenger"], matches_per_player=20, db_path=str(tmp_path / "m.sqlite"),
                      jsonl_path=str(tmp_path / "m.jsonl"))
    client = RiotClient("RGAPI-test", "vn2", "sea", cfg,
                        client=httpx.Client(transport=httpx.MockTransport(handler)),
                        sleep=lambda s: slept.append(s))
    store = MatchStore(cfg.db_path)
    try:
        stats = RiotCrawler(client, store, cfg).run(patch.set_number)
        assert stats["done"] == 1 and stats["skipped"] == 2 and stats["failed"] == 1
        assert stats["kept_this_run"] == 1
        assert 3.5 in slept and 1.0 in slept                  # Retry-After (+margin), 5xx backoff
        assert set(seen_headers) == {"RGAPI-test"}
        lobbies = load_lobbies(store, patch, 12)
        assert len(lobbies) == 1 and lobbies[0].match_id == "VN2_1"
        assert lobbies[0].placements == [1, 2, 3, 4, 5, 6, 7, 8]
        # resumable: a second run only re-queues and never re-downloads stored matches
        before = client.requests_made
        RiotCrawler(client, store, cfg).download_matches(patch.set_number)
        assert client.requests_made == before
    finally:
        store.close()
        client.close()
    assert len((tmp_path / "m.jsonl").read_text().strip().splitlines()) == 1


def test_invalid_key_raises() -> None:
    handler = lambda request: httpx.Response(403, json={})  # noqa: E731
    client = RiotClient("bad", "vn2", "sea", CrawlConfig(),
                        client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda s: None)
    with pytest.raises(RiotAuthError):
        client.league("challenger")
    client.close()


def test_match_to_lobby_maps_names_and_positions(tmp_path) -> None:
    patch = build_synthetic_patch_data()
    match = _fake_match(7, patch)
    next(p for p in match["info"]["participants"] if p["placement"] == 1)["augments"] = ["TFT_Unknown_Augment"]
    lobby = match_to_lobby(match, patch, max_units=12)
    assert lobby is not None
    from tft_rl.data_pipeline.feature_extractor import FeatureExtractor
    from tft_rl.data_pipeline.dataset import lobbies_to_arrays

    arrays, placements = lobbies_to_arrays([lobby], patch, FeatureExtractor(patch), 12)
    assert arrays["unit_cont"].shape == (8, 12, 32) and placements.shape == (1, 8)
    assert placements[0].tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert np.isfinite(arrays["unit_cont"]).all()
    for b, board in enumerate(lobby.boards):
        champs = [patch.champions[c] for c, _, _ in board.units]
        if b == 0:
            assert -1 in board.augment_ids                   # unknown augment -> masked slot
        else:
            assert all(aug >= 0 for aug in board.augment_ids)
        assert all(1 <= u[1] <= 3 and len(u[2]) <= 3 for u in board.units)
        if board.units:
            assert champs                                            # sanity: the sample has units
    # range rule: melee units sit on rows 0-1, ranged units on rows 2-3
    pos = arrays["unit_cont"][0][:, 26] * 6.0
    row = arrays["unit_cont"][0][:, 27] * 3.0
    for c, (q, r) in zip((patch.champions[c] for c, _, _ in lobby.boards[0].units), zip(pos, row)):
        if c.stats.attack_range <= 1.0:
            assert r <= 1.5
        else:
            assert r >= 1.5
        assert -0.01 <= q <= 6.01
