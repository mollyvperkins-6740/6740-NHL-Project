from collections import defaultdict
import pandas as pd

from GLOBAL_VARIABLES import SHIFT_TYPE, FORWARD_POS, TEAM, PROC_DIR, SHIFT_TYPE, FIVE_ON_FIVE, SHOT_EVENTS
from nhl_api_tools import load, game_seconds

#For every second of every game, record which Bruins skaters were on the ice (from the shift charts)
#and whether it was 5v5. A forward line is the set of three Bruins forwards on the ice together at 5v5;
#a defense pair is the two defensemen. Shots and goals are credited to whoever was on the ice at the time.

def on_ice_by_second(shifts, length):
    """{team: [set of player ids on the ice during second s]} for s in 0..length-1."""
    on_ice = defaultdict(lambda: [set() for _ in range(length)])
    for s in shifts:
        if s["typeCode"] != SHIFT_TYPE or not s["startTime"] or not s["endTime"]:
            continue
        start = game_seconds(s["period"], s["startTime"])
        end = game_seconds(s["period"], s["endTime"])
        for sec in range(start, min(end, length)):
            on_ice[s["teamAbbrev"]][sec].add(s["playerId"])
    return on_ice


def five_on_five_units(bos, other, positions):
    """(forward line, defense pair) on the ice for the Bruins at 5v5, else (None, None)."""
    skaters = lambda team: [p for p in team if positions.get(p) != "G"]
    goalie = lambda team: any(positions.get(p) == "G" for p in team)
    if not (len(skaters(bos)) == 5 and len(skaters(other)) == 5 and goalie(bos) and goalie(other)):
        return None, None
    fwd = tuple(sorted(p for p in bos if positions.get(p) in FORWARD_POS))
    dmen = tuple(sorted(p for p in bos if positions.get(p) == "D"))
    return (fwd if len(fwd) == 3 else None), (dmen if len(dmen) == 2 else None)


def game_lines(game_id):
    """Per-game 5v5 TOI and events for every Bruins forward line and defense pair, the assists,
    and the full names of the Bruins forwards who dressed."""
    pbp, shifts = load(f"pbp_{game_id}"), load(f"shifts_{game_id}")["data"]
    positions = {p["playerId"]: p["positionCode"] for p in pbp["rosterSpots"]}
    names = {p["playerId"]: p["lastName"]["default"] for p in pbp["rosterSpots"]}
    bos_id = pbp["homeTeam"]["id"] if pbp["homeTeam"]["abbrev"] == TEAM else pbp["awayTeam"]["id"]
    opp = pbp["awayTeam"]["abbrev"] if pbp["homeTeam"]["abbrev"] == TEAM else pbp["homeTeam"]["abbrev"]
    forwards = {p["playerId"]: f"{p['firstName']['default']} {p['lastName']['default']}"
                for p in pbp["rosterSpots"] if p["teamId"] == bos_id and p["positionCode"] in FORWARD_POS}

    length = max(game_seconds(s["period"], s["endTime"]) for s in shifts
                 if s["typeCode"] == SHIFT_TYPE and s["endTime"])
    on_ice = on_ice_by_second(shifts, length)

    def units(sec):
        return five_on_five_units(on_ice[TEAM][sec], on_ice[opp][sec], positions)

    stats = defaultdict(lambda: {"toi": 0, "gf": 0, "ga": 0, "sf": 0, "sa": 0})
    for sec in range(length):
        for unit in units(sec):
            if unit:
                stats[unit]["toi"] += 1

    assists = []
    for play in pbp["plays"]:
        kind, period = play["typeDescKey"], play["periodDescriptor"]
        if kind not in SHOT_EVENTS or period["periodType"] == "SO":
            continue
        ours = play["details"]["eventOwnerTeamId"] == bos_id
        if kind == "goal" and ours:
            d = play["details"]
            for key in ("assist1PlayerId", "assist2PlayerId"):
                if d.get(key):
                    assists.append((names.get(d[key]), names.get(d["scoringPlayerId"])))
        t = game_seconds(period["number"], play["timeInPeriod"])
        if play.get("situationCode") != FIVE_ON_FIVE or not 0 < t <= length:
            continue
        #An event at time t happened during second t-1 (the second leading up to it)
        for unit in units(t - 1):
            if unit:
                side = "f" if ours else "a"
                stats[unit]["s" + side] += 1
                if kind == "goal":
                    stats[unit]["g" + side] += 1

    rows = [{"game_id": game_id, "unit": "-".join(names.get(p, str(p)) for p in unit),
             "ids": " ".join(map(str, unit)), "type": "F" if len(unit) == 3 else "D", **v}
            for unit, v in stats.items()]
    return rows, assists, forwards


def season_table(line_games, unit_type):
    """Season totals and per-60 rates for forward lines ("F") or defense pairs ("D")."""
    t = (line_games[line_games["type"] == unit_type]
         .groupby("unit").agg(games=("game_id", "nunique"), toi=("toi", "sum"),
                              gf=("gf", "sum"), ga=("ga", "sum"),
                              sf=("sf", "sum"), sa=("sa", "sum")))
    t["toi_min"] = t.pop("toi") / 60
    for c in ("gf", "ga", "sf", "sa"):
        t[f"{c}60"] = 60 * t[c] / t["toi_min"]
    t["gf_pct"] = t["gf"] / (t["gf"] + t["ga"])
    t["sf_pct"] = t["sf"] / (t["sf"] + t["sa"])
    return t.sort_values("toi_min", ascending=False).round(3)


def game_results(games):
    rows = []
    for g in games:
        home = g["homeTeam"]["abbrev"] == TEAM
        us, them = (g["homeTeam"], g["awayTeam"]) if home else (g["awayTeam"], g["homeTeam"])
        extra = g.get("gameOutcome", {}).get("lastPeriodType", "REG")
        result = "W" if us["score"] > them["score"] else ("L" if extra == "REG" else "OTL")
        rows.append({"game_id": g["id"], "date": g["gameDate"], "home": home,
                     "opponent": them["abbrev"], "gf": us["score"], "ga": them["score"],
                     "result": result, "decided_in": extra})
    return pd.DataFrame(rows)


def build_all(games):
    """Game results, per-game line stats, season line and pair tables, assists and forward names."""
    results = game_results(games)
    results.to_csv(PROC_DIR / "games.csv", index=False)

    rows, assists, forwards = [], [], {}
    for g in games:
        game_rows, game_assists, game_forwards = game_lines(g["id"])
        rows += game_rows
        assists += game_assists
        forwards.update(game_forwards)
    line_games = pd.DataFrame(rows)
    line_games.to_csv(PROC_DIR / "line_games.csv", index=False)

    lines = season_table(line_games, "F")
    pairs = season_table(line_games, "D")
    lines.to_csv(PROC_DIR / "lines_season.csv")
    pairs.to_csv(PROC_DIR / "pairs_season.csv")

    assist_counts = (pd.DataFrame(assists, columns=["assister", "scorer"])
                     .value_counts().rename("assists").reset_index())
    assist_counts.to_csv(PROC_DIR / "assists.csv", index=False)
    return results, line_games, lines, pairs, assist_counts, forwards
