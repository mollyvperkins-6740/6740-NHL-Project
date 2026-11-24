import json
import time
import pandas as pd
import requests

from GLOBAL_VARIABLES import VERBOSE, RAW_DIR, PROC_DIR, TEAM, SEASON

SCHEDULE_URL = f"https://api-web.nhle.com/v1/club-schedule-season/{TEAM}/{SEASON}"
PBP_URL = "https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play"
SHIFTS_URL = "https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId={game_id}"
STANDINGS_URL = "https://api-web.nhle.com/v1/standings/{date}"

def get_json(url, cache_name, pause=0.25):
    """GET a URL and cache the JSON response under data/raw so reruns never re-download."""
    path = RAW_DIR / f"{cache_name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            data = r.json()
            path.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(pause)
            return data
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def load(name):
    return json.loads((RAW_DIR / f"{name}.json").read_text(encoding="utf-8"))


def game_seconds(period, mmss):
    """Seconds elapsed since the opening faceoff (regular periods are 20 minutes)."""
    if not mmss:
        return None
    m, s = mmss.split(":")
    return (period - 1) * 1200 + int(m) * 60 + int(s)


def regular_season_games():
    """The schedule entries for every regular-season (gameType 2) game."""
    schedule = get_json(SCHEDULE_URL, f"schedule_{TEAM}_{SEASON}")
    return [g for g in schedule["games"] if g["gameType"] == 2]


def fetch_all():
    """Make sure play-by-play and shifts are cached for every regular-season game, then get the standings."""
    games = regular_season_games()
    for i, g in enumerate(games, 1):
        get_json(PBP_URL.format(game_id=g["id"]), f"pbp_{g['id']}")
        get_json(SHIFTS_URL.format(game_id=g["id"]), f"shifts_{g['id']}")
        if i % 20 == 0 and VERBOSE:
            print(f"  {i}/{len(games)} games ready")
    print(f"All {len(games)} regular-season games cached in data/raw")
    fetch_standings(games)
    return games


def fetch_standings(games):
    """Final regular-season standings: step forward from the Bruins' last game until every team has played 82."""
    last_game = pd.Timestamp(max(g["gameDate"] for g in games))
    for days in range(1, 10):
        date = (last_game + pd.Timedelta(days=days)).strftime("%Y-%m-%d")
        standings = get_json(STANDINGS_URL.format(date=date), f"standings_{date}")["standings"]
        if all(t["gamesPlayed"] == 82 for t in standings):
            break
    table = pd.DataFrame([{
        "team": t["teamAbbrev"]["default"],
        "conference": t["conferenceName"],
        "division": t["divisionName"],
        "gp": t["gamesPlayed"],
        "w": t["wins"], "l": t["losses"], "otl": t["otLosses"],
        "pts": t["points"],
        "rw": t.get("regulationWins"), "row": t.get("regulationPlusOtWins"),
        "gf": t["goalFor"], "ga": t["goalAgainst"],
    } for t in standings])
    table.to_csv(PROC_DIR / "standings_final.csv", index=False)
    print(f"Final standings from {date} saved to data/processed/standings_final.csv")
    return table
