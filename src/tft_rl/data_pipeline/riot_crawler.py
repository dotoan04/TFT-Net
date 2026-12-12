"""Riot TFT match-v1 crawler for Challenger / Grandmaster / Master ladders.

* Development-key friendly token bucket (default 18 req/s and 95 req/120 s).
* Every match id is stored in SQLite first, so crawling is resumable and de-duplicated.
* Only ranked standard games (``queue_id == 1100``) of the requested set with exactly
  8 participants are kept.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable

import httpx
from dotenv import load_dotenv

from tft_rl.config import CrawlConfig

log = logging.getLogger(__name__)

PLATFORM_HOSTS = {
    "vn2": "https://vn2.api.riotgames.com",
    "kr": "https://kr.api.riotgames.com",
    "na1": "https://na1.api.riotgames.com",
    "euw1": "https://euw1.api.riotgames.com",
}
REGION_HOSTS = {
    "sea": "https://sea.api.riotgames.com",
    "asia": "https://asia.api.riotgames.com",
    "americas": "https://americas.api.riotgames.com",
    "europe": "https://europe.api.riotgames.com",
}
RANKED_QUEUE_ID = 1100
_LEAGUE_ENDPOINT = {
    "challenger": "challenger",
    "grandmaster": "grandmaster",
    "master": "master",
}


class RiotAuthError(RuntimeError):
    """The API key is missing, expired or not allowed for this endpoint."""


class RiotRequestError(RuntimeError):
    """A request kept failing after all retries."""


class TokenBucket:
    """Sliding-window limiter honouring several ``(max_requests, window_seconds)`` limits."""

    def __init__(
        self,
        limits: Iterable[tuple[int, float]],
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.limits = [(int(n), float(w)) for n, w in limits]
        self.clock = clock
        self.sleep = sleep
        self._stamps: deque[float] = deque(maxlen=max(n for n, _ in self.limits))
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            while True:
                now = self.clock()
                wait = 0.0
                for n, window in self.limits:
                    recent = [t for t in self._stamps if now - t < window]
                    if len(recent) >= n:
                        wait = max(wait, window - (now - recent[0]) + 0.01)
                if wait <= 0:
                    self._stamps.append(now)
                    return
                self.sleep(wait)


class MatchStore:
    """SQLite cache of ladder players, pending match ids and downloaded matches."""

    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS players (
                puuid TEXT PRIMARY KEY, tier TEXT, summoner_id TEXT, league TEXT
            );
            CREATE TABLE IF NOT EXISTS matches (
                match_id TEXT PRIMARY KEY,
                source_puuid TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                json TEXT,
                game_version TEXT,
                set_number INTEGER,
                queue_id INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_matches_status ON matches(status);
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # -- players -----------------------------------------------------------------------
    def add_player(self, puuid: str, tier: str, summoner_id: str | None, league: str) -> None:
        self.conn.execute(
            "INSERT INTO players(puuid, tier, summoner_id, league) VALUES (?,?,?,?) "
            "ON CONFLICT(puuid) DO UPDATE SET tier=excluded.tier, league=excluded.league",
            (puuid, tier, summoner_id, league),
        )

    def players(self) -> list[tuple[str, str]]:
        return [(r[0], r[1]) for r in self.conn.execute("SELECT puuid, tier FROM players")]

    # -- matches -----------------------------------------------------------------------
    def add_match_id(self, match_id: str, puuid: str) -> bool:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO matches(match_id, source_puuid, status) VALUES (?,?,'pending')",
            (match_id, puuid),
        )
        return cur.rowcount > 0

    def pending_matches(self, limit: int | None = None) -> list[tuple[str, str]]:
        sql = "SELECT match_id, source_puuid FROM matches WHERE status='pending' ORDER BY rowid"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [(r[0], r[1]) for r in self.conn.execute(sql)]

    def mark_skipped(self, match_id: str, info: dict[str, Any]) -> None:
        self.conn.execute(
            "UPDATE matches SET status='skipped', game_version=?, set_number=?, queue_id=? WHERE match_id=?",
            (info.get("game_version"), info.get("tft_set_number"), info.get("queue_id"), match_id),
        )

    def save_match(self, match_id: str, match: dict[str, Any]) -> None:
        info = match.get("info", {})
        self.conn.execute(
            "UPDATE matches SET status='done', json=?, game_version=?, set_number=?, queue_id=? "
            "WHERE match_id=?",
            (json.dumps(match, separators=(",", ":")), info.get("game_version"),
             info.get("tft_set_number"), info.get("queue_id"), match_id),
        )

    def mark_failed(self, match_id: str) -> None:
        self.conn.execute("UPDATE matches SET status='failed' WHERE match_id=?", (match_id,))

    def commit(self) -> None:
        self.conn.commit()

    def counts(self) -> dict[str, int]:
        rows = self.conn.execute("SELECT status, COUNT(*) FROM matches GROUP BY status")
        return {str(s): int(n) for s, n in rows}

    def iter_done(self) -> Iterable[dict[str, Any]]:
        for (raw,) in self.conn.execute("SELECT json FROM matches WHERE status='done'"):
            yield json.loads(raw)


def match_passes_filter(
    match: dict[str, Any], set_number: int | None, game_version: str | None
) -> bool:
    info = match.get("info") or {}
    if info.get("queue_id") != RANKED_QUEUE_ID:
        return False
    if set_number is not None and info.get("tft_set_number") != set_number:
        return False
    if game_version and game_version not in str(info.get("game_version", "")):
        return False
    return len(info.get("participants") or []) == 8


class RiotClient:
    """Thin Riot API client with rate limiting, 429 handling and 5xx backoff."""

    def __init__(
        self,
        api_key: str,
        platform: str,
        region: str,
        cfg: CrawlConfig | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        cfg = cfg or CrawlConfig()
        self.platform = PLATFORM_HOSTS[platform]
        self.region = REGION_HOSTS[region]
        self.cfg = cfg
        self.sleep = sleep
        self.limiter = TokenBucket(
            [(cfg.rate_per_second, 1.0), (cfg.rate_per_two_minutes, 120.0)], sleep=sleep
        )
        self._client = client or httpx.Client(timeout=30.0)
        self._headers = {"X-Riot-Token": api_key}
        self.requests_made = 0

    def close(self) -> None:
        self._client.close()

    def _get(self, base: str, route: str, params: dict[str, Any] | None = None, retries: int = 5) -> Any:
        url = f"{base}{route}"
        for attempt in range(retries + 1):
            self.limiter.acquire()
            self.requests_made += 1
            try:
                resp = self._client.get(url, params=params, headers=self._headers)
            except httpx.HTTPError as exc:
                if attempt >= retries:
                    raise RiotRequestError(f"{url}: {exc}") from exc
                self.sleep(min(2.0**attempt, 30.0))
                continue
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404:
                return None
            if resp.status_code in (401, 403):
                raise RiotAuthError(f"{resp.status_code} from {route}: check RIOT_API_KEY")
            if resp.status_code == 429:
                wait = float(resp.headers.get("Retry-After", "5") or 5)
                log.warning("429 rate limited on %s; sleeping %.1fs", route, wait)
                self.sleep(wait + 0.5)
                continue
            if resp.status_code >= 500:
                self.sleep(min(2.0**attempt, 30.0))
                continue
            raise RiotRequestError(f"{resp.status_code} from {route}: {resp.text[:200]}")
        raise RiotRequestError(f"{url}: exceeded {retries} retries")

    # -- endpoints -----------------------------------------------------------------------
    def league(self, tier: str) -> dict[str, Any]:
        return self._get(self.platform, f"/tft/league/v1/{_LEAGUE_ENDPOINT[tier]}") or {}

    def summoner_by_id(self, summoner_id: str) -> dict[str, Any] | None:
        return self._get(self.platform, f"/tft/summoner/v1/summoners/{summoner_id}")

    def match_ids(self, puuid: str, count: int = 20, start: int = 0) -> list[str]:
        return self._get(
            self.region, f"/tft/match/v1/matches/by-puuid/{puuid}/ids",
            params={"count": count, "start": start},
        ) or []

    def match(self, match_id: str) -> dict[str, Any] | None:
        return self._get(self.region, f"/tft/match/v1/matches/{match_id}")


class RiotCrawler:
    """Collects high-elo players, their recent match ids and the match payloads."""

    def __init__(self, client: RiotClient, store: MatchStore, cfg: CrawlConfig | None = None) -> None:
        self.client = client
        self.store = store
        self.cfg = cfg or CrawlConfig()

    def collect_players(self) -> int:
        added = 0
        for tier in self.cfg.tiers:
            league = self.client.league(tier)
            for entry in league.get("entries", []):
                puuid = entry.get("puuid")
                summoner_id = entry.get("summonerId")
                if not puuid and summoner_id:  # legacy entries without puuid
                    summ = self.client.summoner_by_id(summoner_id)
                    puuid = (summ or {}).get("puuid")
                if not puuid:
                    continue
                self.store.add_player(puuid, tier, summoner_id, league.get("name", tier))
                added += 1
            self.store.commit()
            log.info("Collected %s players from %s", len(league.get("entries", [])), tier)
        return added

    def collect_match_ids(self) -> int:
        new = 0
        for puuid, _tier in self.store.players():
            ids = self.client.match_ids(puuid, count=self.cfg.matches_per_player)
            for mid in ids:
                new += int(self.store.add_match_id(mid, puuid))
            self.store.commit()
        log.info("Queued %d new match ids", new)
        return new

    def download_matches(self, set_number: int | None, limit: int | None = None,
                         jsonl_path: str | Path | None = None) -> int:
        pending = self.store.pending_matches(limit or self.cfg.max_matches)
        jsonl = Path(jsonl_path) if jsonl_path else None
        if jsonl:
            jsonl.parent.mkdir(parents=True, exist_ok=True)
        kept = 0
        for i, (match_id, _puuid) in enumerate(pending, start=1):
            try:
                match = self.client.match(match_id)
            except RiotRequestError as exc:
                log.warning("match %s failed: %s", match_id, exc)
                self.store.mark_failed(match_id)
                self.store.commit()
                continue
            if match is None:
                self.store.mark_failed(match_id)
            elif match_passes_filter(match, set_number, self.cfg.game_version):
                self.store.save_match(match_id, match)
                if jsonl:
                    with jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(match, separators=(",", ":")) + "\n")
                kept += 1
            else:
                self.store.mark_skipped(match_id, match.get("info", {}))
            if i % 20 == 0:
                self.store.commit()
                log.info("Downloaded %d/%d (kept %d)", i, len(pending), kept)
        self.store.commit()
        log.info("Finished %d matches, kept %d ranked games", len(pending), kept)
        return kept

    def run(self, set_number: int | None) -> dict[str, int]:
        self.collect_players()
        self.collect_match_ids()
        kept = self.download_matches(set_number, jsonl_path=self.cfg.jsonl_path)
        stats = self.store.counts()
        stats["kept_this_run"] = kept
        stats["requests"] = self.client.requests_made
        return stats


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Crawl high-elo ranked TFT matches into SQLite/JSONL")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--platform", default=os.environ.get("RIOT_PLATFORM", "vn2"), choices=sorted(PLATFORM_HOSTS))
    parser.add_argument("--region", default=os.environ.get("RIOT_REGION", "sea"), choices=sorted(REGION_HOSTS))
    parser.add_argument("--set-number", type=int, default=None, help="keep only this set (default: newest parsed patch)")
    parser.add_argument("--db", default=None)
    parser.add_argument("--jsonl", default=None)
    parser.add_argument("--max-matches", type=int, default=None)
    parser.add_argument("--matches-per-player", type=int, default=None)
    parser.add_argument("--tiers", nargs="+", default=None, choices=sorted(_LEAGUE_ENDPOINT))
    parser.add_argument("--game-version", default=None, help="substring of info.game_version, e.g. '<Releases/17.5>'")
    args = parser.parse_args(argv)

    load_dotenv(args.env_file)
    api_key = os.environ.get("RIOT_API_KEY", "")
    if not api_key:
        raise SystemExit("RIOT_API_KEY is not set (put it in .env or the environment)")

    cfg = CrawlConfig()
    for field, value in (
        ("db_path", args.db), ("jsonl_path", args.jsonl), ("max_matches", args.max_matches),
        ("matches_per_player", args.matches_per_player), ("game_version", args.game_version),
        ("tiers", args.tiers),
    ):
        if value is not None:
            setattr(cfg, field, value)

    set_number = args.set_number
    if set_number is None:
        try:
            from tft_rl.config import Config

            from tft_rl.data_pipeline.patch_schema import PatchData

            set_number = PatchData.load(Config().resolve_patch_path()).set_number
        except FileNotFoundError:
            log.warning("No parsed patch found; keeping ranked games of every set (use --set-number)")
            set_number = None

    store = MatchStore(cfg.db_path)
    client = RiotClient(api_key, args.platform, args.region, cfg)
    try:
        stats = RiotCrawler(client, store, cfg).run(set_number)
        log.info("Done: %s", stats)
    finally:
        client.close()
        store.close()


if __name__ == "__main__":
    main()
