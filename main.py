# Orchestrator script

from nhl_api_tools import fetch_all
from process_lines import build_all
from gmm import run_gmm

from GLOBAL_VARIABLES import VERBOSE, RAW_DIR, PROC_DIR, FIG_DIR, MIN_FWD_TOI, MIN_GAME_TOI, N_LINES

for d in (RAW_DIR, PROC_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

#Step 1 - data (cached in data/raw, so only missing games are downloaded) and final standings
games = fetch_all()

#Step 2 - 5v5 line combinations, defense pairs and assists
results, line_games, lines, pairs, assists, forwards = build_all(games)
record = results["result"].value_counts()
show = ["games", "toi_min", "gf", "ga", "gf60", "ga60", "gf_pct", "sf_pct"]

if VERBOSE:
    print(f"\n2025-26 record: {record.get('W', 0)}-{record.get('L', 0)}-{record.get('OTL', 0)}, "
      f"goals {results['gf'].sum()}-{results['ga'].sum()}")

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

if VERBOSE:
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

#Step 4 - time series analysis to determine stationarity
# Plot goals scored per 60 grouped by line across the season
# GMM-identified top lines: line_names
# Stats for each line in each game: line_games
# Want a line plot, one line per unit, showing goals scored per 60 minutes in each game
# what if we instead did the line plot with the top 4 lines from each individual games? No GMM clustering beforehand?
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf, adfuller
import ruptures as rpt

dates = results.set_index("game_id")["date"]          # game_id -> "YYYY-MM-DD"
fwd = line_games[line_games["type"] == "F"].copy()    # forward trios only
pg = points.set_index(["game_id", "player_id"])[[f"line_{c}" for c in range(1, N_LINES + 1)]]

def trio_line(game_id, ids):
    try:
        probs = pg.loc[[(game_id, int(p)) for p in ids.split()]].mean()
    except KeyError:          # a trio member was under MIN_GAME_TOI that night
        return np.nan
    return probs.values.argmax() + 1

fwd["gmm_line"] = [trio_line(g, i) for g, i in zip(fwd["game_id"], fwd["ids"])]
coverage = fwd.groupby("gmm_line")["toi"].sum() / 60

# Game-level 5v5 stats for each GMM line
df = (fwd.dropna(subset=["gmm_line"])
         .groupby(["gmm_line", "game_id"])[["toi", "gf", "ga", "sf", "sa"]]
         .sum().reset_index())
df = df[df["toi"] >= 300].copy()                      # drop samples under 5 minutes
df["gf60"] = 3600 * df["gf"] / df["toi"]
df["game_date"] = pd.to_datetime(df["game_id"].map(dates))
df["line"] = df["gmm_line"].astype(int).map(lambda c: line_names[c - 1])
df = df.sort_values(["gmm_line", "game_date"])

# Plot: one line per GMM unit, goals per 60 by game
fig, ax = plt.subplots(figsize=(12, 5))
for c, name in enumerate(line_names, start=1):
    d = df[df["gmm_line"] == c]
    ax.plot(d["game_date"], d["gf60"], marker="o", ms=3, lw=1, label=f"Line {c}: {name}")
    #ax.plot(d["game_date"], d["gf60"].rolling(7, min_periods=3).mean(), lw=2.5, alpha=0.8)
ax.set_ylabel("5v5 GF per 60")
ax.set_title("Bruins forward lines: goals per 60 by game, 2025-26")
ax.legend(fontsize=8)
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(FIG_DIR / "ts_gf60_by_line.png", dpi=200)
plt.show()
plt.close(fig)

#Step 5 - find the optimal line deployment in each stationary chunk of the season

#Step 6 - simulate 2025-26 season with optimized strategy

#Step 7 - determine impact on final regular season standings