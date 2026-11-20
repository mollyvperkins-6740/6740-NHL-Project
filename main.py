# Orchestrator script

from nhl_api_tools import fetch_all
from process_lines import build_all
from gmm import run_gmm

from GLOBAL_VARIABLES import RAW_DIR, PROC_DIR, FIG_DIR, MIN_FWD_TOI, MIN_GAME_TOI, N_LINES

for d in (RAW_DIR, PROC_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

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
