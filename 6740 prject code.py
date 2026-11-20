# Molly's original functions for pulling and caching data, 
# with initial processing steps. 

import json
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

#----------------------------------------------------------------------------------------------------------------------
# SETTINGS

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROC_DIR = PROJECT_DIR / "data" / "processed"
FIG_DIR = PROJECT_DIR / "figures"
for d in (RAW_DIR, PROC_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

TEAM = "BOS"
SEASON = "20252026"
FORWARD_POS = {"C", "L", "R"}
SEED = 6740

SCHEDULE_URL = f"https://api-web.nhle.com/v1/club-schedule-season/{TEAM}/{SEASON}"
PBP_URL = "https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play"
SHIFTS_URL = "https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId={game_id}"
STANDINGS_URL = "https://api-web.nhle.com/v1/standings/{date}"

SHIFT_TYPE = 517           # shift rows; goal rows in the shift chart use 505
FIVE_ON_FIVE = "1551"      # situationCode: away goalie, away skaters, home skaters, home goalie
SHOT_EVENTS = {"shot-on-goal", "goal"}

MIN_FWD_TOI = 150          # season 5v5 minutes for a forward to be in the line analysis
MIN_GAME_TOI = 180         # 5v5 seconds in a game for a forward-game to be a GMM data point
N_LINES = 4                # k for the GMM (the proposal's choice); eigengap and BIC are printed to check it
MAX_K = 8                  # largest k tried for the eigengap and BIC

# Validated categorical order (blue, orange, aqua, yellow, magenta, green) and a one-hue blue ramp
LINE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#184f95", "#0d366b"])
SURFACE, INK, INK_2, MISSING = "#fcfcfb", "#0b0b0b", "#52514e", "#f0efec"

#----------------------------------------------------------------------------------------------------------------------
# DATA
#Schedule, play-by-play and shift charts for every regular-season game, plus the final standings.
#Every response is cached in data/raw, so reruns only download what is missing.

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
        if i % 20 == 0:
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

#----------------------------------------------------------------------------------------------------------------------
# LINES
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

#----------------------------------------------------------------------------------------------------------------------
# GMM
#1. Forward-game data: for every game and every regular forward with at least MIN_GAME_TOI seconds at 5v5,
#   a vector over the regular forwards: the share of his 5v5 time that night spent with each of them
#   (his own entry is 1). Linemates have nearly the same vector, so each line forms a cluster.
#2. GMM on those vectors. Each forward-game gets a probability of belonging to each line, and a player's
#   line membership is the average over his games, weighted by 5v5 time. A player who moved between
#   lines splits his membership.
#3. Checks on k: the BIC of the GMM, and the eigengap of the normalized Laplacian of the season
#   shared-ice-time matrix A (shared seconds / the smaller of the two players' seconds).

def forward_game_toi(line_games):
    """5v5 seconds per (game, forward) and per (game, forward a, forward b) together, from the trio rows."""
    alone, together = defaultdict(int), defaultdict(int)
    trios = line_games.loc[line_games["type"] == "F", ["game_id", "ids", "toi"]]
    for game_id, ids, toi in trios.itertuples(index=False):
        trio = [int(p) for p in ids.split()]
        for p in trio:
            alone[game_id, p] += toi
        for a, b in combinations(trio, 2):
            together[game_id, a, b] += toi
    return alone, together


def season_affinity(alone, together):
    """Regular forwards (most 5v5 TOI first), their season 5v5 minutes, and the normalized shared-TOI matrix."""
    season = defaultdict(int)
    for (_, p), s in alone.items():
        season[p] += s
    regulars = sorted((p for p, s in season.items() if s / 60 >= MIN_FWD_TOI), key=lambda p: -season[p])
    idx = {p: i for i, p in enumerate(regulars)}
    W = np.zeros((len(regulars), len(regulars)))
    for (_, a, b), s in together.items():
        if a in idx and b in idx:
            W[idx[a], idx[b]] += s
            W[idx[b], idx[a]] += s
    toi = np.array([season[p] for p in regulars], dtype=float)
    return regulars, toi / 60, W / np.minimum.outer(toi, toi)


def forward_game_vectors(alone, together, regulars):
    """One row per (game, regular forward) with enough 5v5 time: share of his time spent with each regular."""
    idx = {p: i for i, p in enumerate(regulars)}
    keys = sorted(k for k, s in alone.items() if k[1] in idx and s >= MIN_GAME_TOI)
    X = np.zeros((len(keys), len(regulars)))
    for row, (game_id, p) in enumerate(keys):
        X[row, idx[p]] = 1
        for q in regulars:
            if q != p:
                X[row, idx[q]] = together[(game_id, *sorted((p, q)))] / alone[game_id, p]
    points = pd.DataFrame(keys, columns=["game_id", "player_id"])
    points["toi_sec"] = [alone[k] for k in keys]
    return points, X


def eigengap(A):
    """Eigenvalues (ascending) of L = I - D^-1/2 A D^-1/2, and the k (2..MAX_K) with the largest gap
    between eigenvalue k and eigenvalue k+1."""
    d = 1 / np.sqrt(A.sum(axis=1))
    eigenvalues = np.linalg.eigvalsh(np.eye(len(A)) - d[:, None] * A * d[None, :])
    gaps = np.diff(eigenvalues[:MAX_K + 1])
    return eigenvalues, int(np.argmax(gaps[1:]) + 2)


def fit_gmm(X, k):
    #Diagonal covariances: a line's vectors vary mostly along each player's own axis (who was in or out that night)
    return GaussianMixture(n_components=k, covariance_type="diag", reg_covar=1e-4, n_init=10,
                           random_state=SEED).fit(X)


def run_gmm(line_games, forwards, games, k=N_LINES):
    alone, together = forward_game_toi(line_games)
    regulars, season_toi, A = season_affinity(alone, together)
    points, X = forward_game_vectors(alone, together, regulars)
    eigenvalues, eigengap_k = eigengap(A)
    bic = {j: fit_gmm(X, j).bic(X) for j in range(2, MAX_K + 1)}

    gmm = fit_gmm(X, k)
    probs = gmm.predict_proba(X)

    #Number the lines by the average 5v5 seconds per game of the forward-games in them, so Line 1 plays the most
    assigned = probs.argmax(axis=1)
    order = np.argsort([-points.toi_sec[assigned == c].mean() if (assigned == c).any() else 0 for c in range(k)])
    probs, means = probs[:, order], gmm.means_[order]
    assigned = probs.argmax(axis=1)
    cols = [f"line_{c + 1}" for c in range(k)]
    points[cols] = probs
    points["line"] = assigned + 1

    #Each line is named after the three regulars with the largest values in its mean vector
    short = lambda p: forwards[p].split(" ", 1)[-1]
    line_names = [" - ".join(short(regulars[i]) for i in np.argsort(-m)[:3]) for m in means]

    #Player membership: average of the forward-game probabilities, weighted by 5v5 time
    weighted = points[cols].mul(points.toi_sec, axis=0).groupby(points.player_id).sum()
    memberships = weighted.div(points.groupby("player_id").toi_sec.sum(), axis=0).reindex(regulars)
    memberships.insert(0, "games", points.groupby("player_id").size().reindex(regulars).to_numpy())
    memberships.insert(0, "toi_5v5_min", season_toi.round(1))
    memberships.insert(0, "name", [forwards[p] for p in regulars])
    memberships["line"] = memberships[cols].to_numpy().argmax(axis=1) + 1
    memberships = memberships.sort_values(["line", "toi_5v5_min"], ascending=[True, False]).round(3)
    memberships.reset_index().to_csv(PROC_DIR / "gmm_memberships.csv", index=False)
    points.to_csv(PROC_DIR / "gmm_forward_games.csv", index=False)

    plot_k_checks(eigenvalues, eigengap_k, bic, k)
    plot_points(X, assigned, line_names, k)
    plot_memberships(memberships, line_names, k)
    plot_timeline(points, memberships, games, line_names, k)
    plot_shared_toi(A, memberships, regulars, k)
    return memberships, line_names, points, eigenvalues, eigengap_k, bic

#----------------------------------------------------------------------------------------------------------------------
# PLOTS

def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)


def save(fig, name):
    """Save the figure to figures/ and show it (close the window to continue)."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200)
    plt.show()
    plt.close(fig)


def line_label(c, line_names):
    return f"Line {c + 1}: {line_names[c]}"


def plot_k_checks(eigenvalues, eigengap_k, bic, k):
    """Left: Laplacian eigenvalues with the largest gap. Right: GMM BIC by k (lower is better)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    n = min(len(eigenvalues), MAX_K + 2)
    left.plot(range(1, n + 1), eigenvalues[:n], color=LINE_COLORS[0], lw=2, marker="o", markersize=7)
    left.annotate("", xy=(eigengap_k + 1, eigenvalues[eigengap_k]),
                  xytext=(eigengap_k, eigenvalues[eigengap_k - 1]), arrowprops=dict(arrowstyle="<->", color=INK_2))
    left.text(eigengap_k + 1.15, (eigenvalues[eigengap_k - 1] + eigenvalues[eigengap_k]) / 2,
              f"largest gap: k = {eigengap_k}", color=INK, fontsize=9, va="center")
    left.set_xticks(range(1, n + 1))
    left.set_xlabel("Eigenvalue index", color=INK_2)
    left.set_ylabel("Eigenvalue of normalized Laplacian", color=INK_2)
    left.set_title("Eigengap of season shared ice time", loc="left", fontsize=10, color=INK)

    ks = list(bic)
    right.plot(ks, [bic[j] for j in ks], color=LINE_COLORS[0], lw=2, marker="o", markersize=7)
    best = min(bic, key=bic.get)
    right.scatter([best], [bic[best]], s=120, facecolor="none", edgecolor=INK, lw=1.5, zorder=3)
    right.annotate(f"lowest BIC: k = {best}", (best, bic[best]), xytext=(8, 10), textcoords="offset points",
                   fontsize=9, color=INK)
    right.set_xticks(ks)
    right.set_xlabel("Number of lines k", color=INK_2)
    right.set_ylabel("BIC (lower is better)", color=INK_2)
    right.set_title("GMM on forward-game data", loc="left", fontsize=10, color=INK)
    for ax in (left, right):
        ax.axvline(k, color=INK_2, ls=":", lw=1)
        ax.text(k, ax.get_ylim()[1], f" k = {k} used", color=INK_2, fontsize=8, va="top")
        ax.grid(axis="y", color=MISSING, lw=0.8)
        style(ax)
    save(fig, "gmm_k_checks.png")


def plot_points(X, assigned, line_names, k):
    """Every forward-game projected to 2D with PCA, colored by its most likely line."""
    xy = PCA(n_components=2).fit_transform(X)
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in range(k):
        mask = assigned == c
        ax.scatter(xy[mask, 0], xy[mask, 1], s=18, color=LINE_COLORS[c], edgecolor=SURFACE, linewidth=0.5,
                   alpha=0.85, label=line_label(c, line_names))
    ax.set_xlabel("PC1 of forward-game vectors", color=INK_2)
    ax.set_ylabel("PC2 of forward-game vectors", color=INK_2)
    ax.set_title("Forward-games colored by most likely GMM line (one point = one player in one game)",
                 loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, markerscale=1.5)
    ax.grid(color=MISSING, lw=0.8)
    style(ax)
    save(fig, "gmm_forward_games.png")


def plot_memberships(memberships, line_names, k):
    """Players x lines heatmap of season line membership (time-weighted average GMM probability)."""
    P = memberships[[f"line_{c + 1}" for c in range(k)]].to_numpy()
    fig, ax = plt.subplots(figsize=(1.6 * k + 3, 0.35 * len(P) + 1.8))
    im = ax.imshow(P, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(P.shape[0]):
        for j in range(k):
            ax.text(j, i, f"{P[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color=SURFACE if P[i, j] > 0.6 else INK)
    ax.set_xticks(range(k), [line_label(c, line_names).replace(": ", "\n") for c in range(k)])
    ax.set_yticks(range(len(P)), memberships["name"])
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Share of the player's 5v5 time on this line", color=INK_2, fontsize=9)
    cb.outline.set_visible(False)
    ax.set_title("GMM line membership over the season", loc="left", fontsize=10, color=INK)
    save(fig, "gmm_memberships.png")


def plot_timeline(points, memberships, games, line_names, k):
    """Players x games: each cell colored by that night's most likely line, faded when the GMM is unsure.
    Gray cells are games the player missed or played under MIN_GAME_TOI seconds at 5v5."""
    game_ids = [g["id"] for g in sorted(games, key=lambda g: g["gameDate"])]
    col = {g: i for i, g in enumerate(game_ids)}
    row = {p: i for i, p in enumerate(memberships.index)}
    image = np.tile(np.array(to_rgb(MISSING)), (len(row), len(col), 1))
    surface = np.array(to_rgb(SURFACE))
    for game_id, p, line, *probs in points[["game_id", "player_id", "line"] +
                                           [f"line_{c + 1}" for c in range(k)]].itertuples(index=False):
        strength = max(probs)
        image[row[p], col[game_id]] = strength * np.array(to_rgb(LINE_COLORS[line - 1])) + (1 - strength) * surface
    fig, ax = plt.subplots(figsize=(13, 0.35 * len(row) + 2))
    ax.imshow(image, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(row)), memberships["name"])
    ticks = list(range(0, len(game_ids), 10))
    ax.set_xticks(ticks, [str(t + 1) for t in ticks])
    ax.set_xlabel("Game number", color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Patch(color=LINE_COLORS[c], label=line_label(c, line_names)) for c in range(k)]
    handles.append(Patch(color=MISSING, label="Did not play / under 3 min at 5v5"))
    ax.legend(handles=handles, frameon=False, fontsize=8, labelcolor=INK_2, ncol=3,
              loc="upper left", bbox_to_anchor=(0, -0.12))
    ax.set_title("Most likely line for each forward, game by game (faded = GMM less certain)",
                 loc="left", fontsize=10, color=INK)
    save(fig, "gmm_timeline.png")


def plot_shared_toi(A, memberships, regulars, k):
    """Season shared-TOI matrix with players ordered by GMM line, lines boxed off."""
    idx = {p: i for i, p in enumerate(regulars)}
    order = [idx[p] for p in memberships.index]
    M = A[np.ix_(order, order)]
    np.fill_diagonal(M, np.nan)
    cmap = BLUES.copy()
    cmap.set_bad(MISSING)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=np.nanmax(M))
    labels = [n.split(" ", 1)[-1] for n in memberships["name"]]
    ax.set_xticks(range(len(order)), labels, rotation=90)
    ax.set_yticks(range(len(order)), labels)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    for b in np.cumsum(memberships.groupby("line", sort=True).size().to_numpy())[:-1]:
        ax.axhline(b - 0.5, color=INK, lw=1)
        ax.axvline(b - 0.5, color=INK, lw=1)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Share of the smaller player's 5v5 TOI spent together", color=INK_2, fontsize=9)
    cb.outline.set_visible(False)
    ax.set_title(f"Bruins forwards: shared 5v5 ice time, grouped by GMM line (k = {k})",
                 loc="left", fontsize=10, color=INK)
    save(fig, "gmm_shared_toi.png")

#----------------------------------------------------------------------------------------------------------------------
#Step 1 - data (cached in data/raw, so only missing games are downloaded) and final standings
games = fetch_all()

#Step 2 - 5v5 line combinations, defense pairs and assists
results, line_games, lines, pairs, assists, forwards = build_all(games)

record = results["result"].value_counts()
print(f"\n2025-26 record: {record.get('W', 0)}-{record.get('L', 0)}-{record.get('OTL', 0)}, "
      f"goals {results['gf'].sum()}-{results['ga'].sum()}")

show = ["games", "toi_min", "gf", "ga", "gf60", "ga60", "gf_pct", "sf_pct"]
print("\nMost used forward lines at 5v5:")
print(lines[show].head(12).to_string())

print("\nBest forward lines at 5v5 by goal share (at least 30 minutes together):")
print(lines[lines["toi_min"] >= 30].sort_values("gf_pct", ascending=False)[show].head(12).to_string())

print("\nMost used defense pairs at 5v5:")
print(pairs[show].head(8).to_string())

print("\nMost common assist -> scorer combinations (all strengths):")
print(assists.head(15).to_string(index=False))

#Step 3 - forward lines from a GMM on per-game shared 5v5 ice time
memberships, line_names, points, eigenvalues, eigengap_k, bic = run_gmm(line_games, forwards, games)
print(f"\nGMM data: {len(points)} forward-games from {points.player_id.nunique()} regular forwards "
      f"(>= {MIN_FWD_TOI} season 5v5 min, >= {MIN_GAME_TOI} 5v5 sec in the game)")
print(f"Normalized Laplacian eigenvalues: {eigenvalues[:10].round(3).tolist()}")
print(f"Eigengap picks k = {eigengap_k}")
print("GMM BIC by k: " + ", ".join(f"k={j}: {b:,.0f}" for j, b in bic.items()))
print(f"Lowest BIC: k = {min(bic, key=bic.get)}; the GMM uses k = {N_LINES}")

print("\nGMM lines (three players with the largest mean shared-time share):")
for c, line in enumerate(line_names):
    print(f"  Line {c + 1}: {line}  ({(points.line == c + 1).sum()} forward-games)")

print("\nSeason line membership (time-weighted average GMM probability):")
print(memberships.to_string(index=False))
print("\nPlots saved to figures/: gmm_k_checks.png, gmm_forward_games.png, gmm_memberships.png, "
      "gmm_timeline.png, gmm_shared_toi.png")
