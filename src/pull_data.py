"""Pull league-wide regular-season shot data from stats.nba.com and cache it as Parquet.

Usage: python src/pull_data.py

Tries the single league-wide query first (team_id=0, player_id=0). As of Dec 2026
stats.nba.com either answers that query with an empty HTTP 500 or silently truncates
it (2023-24 came back cut off at 102,400 rows, mid-January). So every result is
checked for a full 82-game schedule per team, and anything incomplete falls back to
one query per team, concatenated.
"""

import json
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import shotchartdetail
from nba_api.stats.static import teams
from requests.exceptions import ConnectionError, Timeout

SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25"]
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

REQUEST_TIMEOUT = 120  # seconds
MAX_RETRIES = 5
BACKOFF_BASE = 10  # seconds; doubles after each failed attempt
PAUSE_BETWEEN_REQUESTS = 1.0  # seconds; be polite to stats.nba.com
GAMES_PER_TEAM = 82  # true for every season in SEASONS; shortened seasons would need their own value


class EmptyResponse(Exception):
    """Server returned a non-JSON body (stats.nba.com does this for rejected queries)."""


def fetch(season: str, team_id: int) -> pd.DataFrame:
    """One ShotChartDetail call, retrying on timeouts and dropped connections."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = shotchartdetail.ShotChartDetail(
                team_id=team_id,
                player_id=0,
                season_nullable=season,
                season_type_all_star="Regular Season",
                context_measure_simple="FGA",
                timeout=REQUEST_TIMEOUT,
            )
            return resp.get_data_frames()[0]
        except json.JSONDecodeError as exc:
            raise EmptyResponse(f"{season} team_id={team_id}") from exc
        except (Timeout, ConnectionError) as exc:
            if attempt == MAX_RETRIES:
                raise
            wait = BACKOFF_BASE * 2 ** (attempt - 1)
            print(f"    team_id={team_id}: attempt {attempt}/{MAX_RETRIES} failed "
                  f"({type(exc).__name__}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def incomplete_teams(df: pd.DataFrame) -> dict[str, int]:
    """Teams whose games in df fall short of a full season, mapped to their game count."""
    games = df.groupby("TEAM_ID")["GAME_ID"].nunique() if not df.empty else pd.Series()
    return {
        t["abbreviation"]: int(games.get(t["id"], 0))
        for t in teams.get_teams()
        if games.get(t["id"], 0) != GAMES_PER_TEAM
    }


def fetch_season(season: str) -> pd.DataFrame:
    try:
        df = fetch(season, team_id=0)
        short = incomplete_teams(df)
        if not short:
            return df
        print(f"  league-wide query incomplete ({len(df):,} rows, {len(short)} teams "
              f"short of {GAMES_PER_TEAM} games); falling back to per-team")
    except EmptyResponse:
        print("  league-wide query rejected by server; falling back to per-team")

    frames = []
    for team in sorted(teams.get_teams(), key=lambda t: t["abbreviation"]):
        time.sleep(PAUSE_BETWEEN_REQUESTS)
        df = fetch(season, team_id=team["id"])
        if df.empty:
            raise RuntimeError(f"{season}: no shots for {team['abbreviation']}")
        print(f"    {team['abbreviation']}: {len(df):,}")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["GAME_ID", "GAME_EVENT_ID"], ignore_index=True)
    short = incomplete_teams(df)
    if short:
        raise RuntimeError(f"{season}: per-team pull still incomplete (games per team: {short})")
    return df


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for season in SEASONS:
        path = RAW_DIR / f"shots_{season}.parquet"
        if path.exists():
            print(f"{season}: cached at {path}, skipping")
            continue
        print(f"{season}: fetching...")
        df = fetch_season(season)
        tmp = path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(path)  # atomic, so a crash never leaves a partial cache file
        print(f"{season}: saved {len(df):,} shots to {path}")


if __name__ == "__main__":
    main()
