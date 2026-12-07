# Orchestrator script

from nhl_api_tools import fetch_all
from process_lines import build_all
from gmm import run_gmm

from GLOBAL_VARIABLES import VERBOSE, RAW_DIR, PROC_DIR, FIG_DIR, MIN_FWD_TOI, MIN_GAME_TOI, N_LINES, OBJECTIVE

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

# ----------------------------------------------------------------------------------------------------------------------
# Step 4 - time dependence: label each trio by game, then segment each line's series on the training half

import numpy as np
import pandas as pd
import pulp
from scipy.stats import poisson

dates = results.set_index("game_id")["date"]
all_games = results.sort_values("date")["game_id"].tolist()
n = len(all_games)
line_ids = list(range(1, N_LINES + 1))
line_cols = [f"line_{c}" for c in line_ids]

# All forward trios at 5v5, then each trio labeled with the GMM line its players most likely belonged to that night
fwd_all = line_games[line_games["type"] == "F"].copy()
post = {(g, p): v for g, p, v in zip(points["game_id"], points["player_id"], points[line_cols].to_numpy())}

def trio_line(game_id, ids):
    vs = [post.get((game_id, int(p))) for p in ids.split()]
    if any(v is None for v in vs):   # a trio member was under MIN_GAME_TOI that night
        return np.nan
    return int(np.mean(vs, axis=0).argmax()) + 1

fwd_all["gmm_line"] = [trio_line(g, i) for g, i in zip(fwd_all["game_id"], fwd_all["ids"])]
fwd = fwd_all.dropna(subset=["gmm_line"]).copy()
fwd["gmm_line"] = fwd["gmm_line"].astype(int)

# Game-by-game 5v5 goals and seconds per line (zero where the line did not play)
per_line = (fwd.groupby(["gmm_line", "game_id"])[["gf", "ga", "toi"]].sum()
            .reindex(pd.MultiIndex.from_product([line_ids, all_games], names=["gmm_line", "game_id"]),
                     fill_value=0))

def segment_poisson(gf, toi, min_seg=10, pen=None):
    """Optimal piecewise-constant Poisson rate for one series. Returns (break indices, total cost)."""
    gf, toi = np.asarray(gf, float), np.asarray(toi, float)
    n_s = len(gf)
    if pen is None:
        pen = 0.5 * np.log(n_s)  # BIC penalty for one extra rate parameter

    def cost(i, j):
        t = toi[i:j].sum()
        if t <= 0:
            return 0.0
        mu = np.maximum(gf[i:j].sum() / t * toi[i:j], 1e-12)
        return -poisson.logpmf(gf[i:j], mu).sum()

    best = np.full(n_s + 1, np.inf)
    best[0] = 0.0
    back = np.zeros(n_s + 1, dtype=int)
    for j in range(min_seg, n_s + 1):
        for i in [0] + list(range(min_seg, j - min_seg + 1)):
            c = best[i] + cost(i, j) + (pen if i > 0 else 0)
            if c < best[j]:
                best[j], back[j] = c, i

    bounds, j = [], n_s
    while j > 0:
        i = back[j]
        if i > 0:
            bounds.append(i)
        j = i
    return sorted(bounds), best[n_s]

# Holdout: break points and rates are fit on the first half only; the second half is for evaluation
split = n // 2
train, test = all_games[:split], all_games[split:]
train_set, test_set = set(train), set(test)
game_idx = {g: i for i, g in enumerate(all_games)}

def line_series(c, games):
    return per_line.loc[c].reindex(games, fill_value=0)

train_bounds = {}
for c in line_ids:
    d = line_series(c, train)
    train_bounds[c], _ = segment_poisson(d["gf"].values, d["toi"].values)
    if VERBOSE:
        print(f"Line {c} train breaks:",
              [pd.to_datetime(dates[train[b]]).date() for b in train_bounds[c]])

def chunk_of(c, idx):
    """0-based chunk index. Games after the training half fall in the last training chunk."""
    return np.searchsorted(train_bounds[c], idx, side="right")

# ----------------------------------------------------------------------------------------------------------------------
# Step 5 - optimal line deployment within each chunk, evaluated on the held-out half

C = 10  # shrinkage pseudo-exposure in hours; tune by cross-validation

# Shrunken GF/60 and GA/60 per (line, chunk), from training games only
rate, rate_ga = {}, {}
for c in line_ids:
    d = line_series(c, train)
    hrs = d["toi"].sum() / 3600
    ch = chunk_of(c, np.arange(split))
    for col, store in (("gf", rate), ("ga", rate_ga)):
        r0 = d[col].sum() / hrs if hrs > 0 else 0.0
        for k in np.unique(ch):
            mk = ch == k
            store[c, k] = (d[col].values[mk].sum() + C * r0) / (d["toi"].values[mk].sum() / 3600 + C)

def game_rate(g, c):
    return rate[c, int(chunk_of(c, game_idx[g]))]

def game_rate_ga(g, c):
    return rate_ga[c, int(chunk_of(c, game_idx[g]))]

def objective_rate(g, c):
    """Per-60 value of a minute for line c in game g under the chosen OBJECTIVE."""
    return game_rate(g, c) - (game_rate_ga(g, c) if OBJECTIVE == "net" else 0.0)

# Team-average training rates for forward minutes outside the four modeled lines
tr = fwd_all[fwd_all["game_id"].isin(train_set)]
r_other = tr["gf"].sum() / (tr["toi"].sum() / 3600)
r_other_ga = tr["ga"].sum() / (tr["toi"].sum() / 3600)
r_other_obj = r_other - (r_other_ga if OBJECTIVE == "net" else 0.0)

# Per-game inputs: forward minutes pool, who dressed, and the per-player minutes cap
pool = fwd_all.groupby("game_id")["toi"].sum() / 60                 # actual 5v5 forward minutes per game
team_gf = fwd_all.groupby("game_id")["gf"].sum()
ptoi = (fwd_all.assign(pid=fwd_all["ids"].str.split()).explode("pid")
        .assign(pid=lambda x: x["pid"].astype(int))
        .groupby(["game_id", "pid"])["toi"].sum() / 60)             # 5v5 minutes per forward per game
P_CAP = ptoi.quantile(0.95)                                         # most 5v5 minutes a forward can play
dressed = ptoi.reset_index().groupby("game_id")["pid"].agg(set).to_dict()

# Forward minutes outside the four modeled lines can't grow past what was really played that night
other_cap = (pool - (fwd.groupby("game_id")["toi"].sum() / 60).reindex(pool.index, fill_value=0)).clip(lower=0)

# Each regular belongs to exactly one line, his highest-membership line, so no player is duplicated
line_players = {c: set(memberships.index[memberships["line"] == c]) for c in line_ids}

def optimize_game(g):
    prob = pulp.LpProblem(f"deploy_{g}", pulp.LpMaximize)
    # PuLP 4: variables are created by the problem
    m = {c: prob.add_variable(f"m_{c}", lowBound=0, upBound=float(P_CAP)) for c in line_ids}
    # Other forwards keep their real minutes, plus whatever the four lines can't physically cover
    # (e.g. a line's regulars were scratched)
    line_room = sum(min(P_CAP, P_CAP * len(line_players[c] & dressed.get(g, set())) / 3) for c in line_ids)
    m_other = prob.add_variable("m_other", lowBound=0,
                                upBound=float(max(other_cap[g], pool[g] - line_room)))

    # Objective: expected goals for (OBJECTIVE = "gf") or expected goal differential (OBJECTIVE = "net")
    prob += (pulp.lpSum(objective_rate(g, c) * m[c] for c in line_ids) + r_other_obj * m_other) / 60

    # Reallocate the game's actual 5v5 forward minutes
    prob += pulp.lpSum(m.values()) + m_other == float(pool[g])

    # Capacity: three forwards on the ice per line minute, each limited to P_CAP,
    # and only dressed players count
    for c in line_ids:
        n_avail = len(line_players[c] & dressed.get(g, set()))
        prob += 3 * m[c] <= float(P_CAP) * n_avail

    # PuLP 4: PULP_CBC_CMD is removed; COIN_CMD takes the same arguments
    stats = prob.solve(pulp.COIN_CMD(msg=False))
    if stats.status != pulp.LpSolveStatus.Optimal:
        raise RuntimeError(f"Game {g}: solver status {stats.status_str}")
    sol = {c: m[c].value() or 0.0 for c in line_ids}
    sol[0] = m_other.value() or 0.0
    return sol

rows = []
for g in all_games:
    sol = optimize_game(g)
    for c in [0] + line_ids:        # line 0 = forwards outside the four modeled lines
        rows.append({"game_id": g, "gmm_line": c, "split": "test" if g in test_set else "train",
                     "opt_min": sol[c], "rate_gf60": r_other if c == 0 else game_rate(g, c)})
opt = pd.DataFrame(rows)

# Actual minutes and goals per line; line 0 is whatever the four lines did not cover
act = per_line.reset_index().rename(columns={"toi": "act_sec", "gf": "act_gf"})
act["act_min"] = act["act_sec"] / 60
opt = (opt.merge(act[["gmm_line", "game_id", "act_min", "act_gf"]], on=["gmm_line", "game_id"], how="left")
          .fillna({"act_min": 0, "act_gf": 0}))
lab = opt[opt["gmm_line"] > 0].groupby("game_id")[["act_min", "act_gf"]].sum()
o = opt["gmm_line"] == 0
opt.loc[o, "act_min"] = opt.loc[o, "game_id"].map(pool - lab["act_min"]).to_numpy()
opt.loc[o, "act_gf"] = opt.loc[o, "game_id"].map(team_gf - lab["act_gf"]).to_numpy()

# Constraint checks: minute totals match the pool, and no line exceeds its capacity
tot_diff = (opt.groupby("game_id")["opt_min"].sum() - pool).abs().max()
bad = 0
for g, grp in opt[opt["gmm_line"] > 0].groupby("game_id"):
    for c, mins in zip(grp["gmm_line"], grp["opt_min"]):
        cap = min(P_CAP, P_CAP * len(line_players[c] & dressed.get(g, set())) / 3)
        if mins > cap + 1e-6:
            bad += 1
            print(f"Violation: game {g}, line {c}: {mins:.2f} > {cap:.2f}")

# Held-out evaluation: pooled test-half rates applied to both optimized and actual minutes
def pooled(gf, sec):
    return gf / (sec / 3600) if sec > 0 else 0.0

test_rate = {c: pooled(line_series(c, test)["gf"].sum(), line_series(c, test)["toi"].sum()) for c in line_ids}
test_rate_ga = {c: pooled(line_series(c, test)["ga"].sum(), line_series(c, test)["toi"].sum()) for c in line_ids}
te = fwd_all[fwd_all["game_id"].isin(test_set)]
test_rate[0] = pooled(te["gf"].sum(), te["toi"].sum())
test_rate_ga[0] = pooled(te["ga"].sum(), te["toi"].sum())

t = opt[opt["game_id"].isin(test_set)].copy()
t["test_rate"] = t["gmm_line"].map(test_rate)
t["test_rate_ga"] = t["gmm_line"].map(test_rate_ga)
for dep in ("opt", "act"):
    t[f"xgf_{dep}"] = t["test_rate"] * t[f"{dep}_min"] / 60
    t[f"xga_{dep}"] = t["test_rate_ga"] * t[f"{dep}_min"] / 60

if VERBOSE:
    print(f"\nStep 5 objective: {'GF - GA' if OBJECTIVE == 'net' else 'GF'}")
    print(f"\nP_CAP (95th pct forward 5v5 min per game): {P_CAP:.1f}")
    print("Line players:", {c: len(p) for c, p in line_players.items()})
    print(f"Max |optimized total - game pool| in minutes: {tot_diff:.4f}; capacity violations: {bad}")
    print(f"Test games: {len(test)}")
    print(f"Minutes  optimized: {t['opt_min'].sum():.1f}   actual: {t['act_min'].sum():.1f}")
    print(f"Expected GF  optimized: {t['xgf_opt'].sum():.2f}   actual minutes: {t['xgf_act'].sum():.2f}")
    print(f"Realized actual GF on test games: {t['act_gf'].sum():.0f}")
    print(f"Held-out gain: {t['xgf_opt'].sum() - t['xgf_act'].sum():+.2f} goals")
    print(f"Expected GA  optimized: {t['xga_opt'].sum():.2f}   actual minutes: {t['xga_act'].sum():.2f}")
    print(f"Held-out goal-differential gain: "
          f"{(t['xgf_opt'] - t['xga_opt']).sum() - (t['xgf_act'] - t['xga_act']).sum():+.2f} goals")
    print("\nMean minutes per game on test games (optimized vs actual):")
    print(t.groupby("gmm_line")[["opt_min", "act_min"]].mean().round(1).to_string())

opt.to_csv(PROC_DIR / "optimal_minutes.csv", index=False)


# ----------------------------------------------------------------------------------------------------------------------
# Step 6 - simulate the 2025-26 season under actual and optimized deployment

from simulate import line_rates, game_inputs, simulate_games, season_standings, hold_real

sim_rates = line_rates(fwd_all)
inp = game_inputs(results, fwd_all, opt, sim_rates)
sims = simulate_games(inp)

bos_act = sims["act"]["bos_pts"].sum(axis=0)
bos_opt = sims["opt"]["bos_pts"].sum(axis=0)
diff = bos_opt - bos_act
is_test = (inp["split"] == "test").to_numpy()
diff_test = sims["opt"]["bos_pts"][is_test].sum(axis=0) - sims["act"]["bos_pts"][is_test].sum(axis=0)

if VERBOSE:
    print("\nFull-season 5v5 line rates used in the simulation (line 0 = unlabeled trios):")
    print(sim_rates.round(2).to_string())
    print(f"\nRegulation goals, real: {inp['fixed_gf'].sum() + fwd_all['gf'].sum()}-"
          f"{inp['fixed_ga'].sum() + fwd_all['ga'].sum()};  "
          f"expected with actual minutes: {inp['fixed_gf'].sum() + inp['lam_f_act'].sum():.1f}-"
          f"{inp['fixed_ga'].sum() + inp['lam_a_act'].sum():.1f};  "
          f"with optimized minutes: {inp['fixed_gf'].sum() + inp['lam_f_opt'].sum():.1f}-"
          f"{inp['fixed_ga'].sum() + inp['lam_a_opt'].sum():.1f}")
    print(f"Simulated seasons: {len(diff):,} per deployment")
    print(f"Bruins points  real: {results['result'].map({'W': 2, 'OTL': 1}).fillna(0).sum():.0f}   "
          f"actual deployment: {bos_act.mean():.1f}   optimized: {bos_opt.mean():.1f}")
    print(f"Points gained (optimized - actual), full season: {diff.mean():+.2f} "
          f"(90% interval {np.percentile(diff, 5):+.0f} to {np.percentile(diff, 95):+.0f})")
    print(f"Points gained, test half only ({is_test.sum()} games): {diff_test.mean():+.2f} "
          f"(90% interval {np.percentile(diff_test, 5):+.0f} to {np.percentile(diff_test, 95):+.0f})")

inp.to_csv(PROC_DIR / "sim_game_inputs.csv")

# ----------------------------------------------------------------------------------------------------------------------
# Step 7 - impact on the final regular-season standings

standings = pd.read_csv(PROC_DIR / "standings_final.csv")
sim_summary, conf_table, real_seed = season_standings(sims, inp, results, standings)

# Held-out version: the training half stays as it really happened, only the test half is simulated
sims_test = hold_real(sims, inp, results, keep=~is_test)
sim_summary_test, _, _ = season_standings(sims_test, inp, results, standings)

if VERBOSE:
    print(f"\nBruins real finish: {real_seed}")
    print("\nBruins outcomes by deployment, whole season simulated:")
    print(sim_summary.round(3).T.to_string())
    print(f"\nBruins outcomes by deployment, first {(~is_test).sum()} games real and test half simulated:")
    print(sim_summary_test.round(3).T.to_string())
    print("\nConference standings, mean simulated points (whole season simulated):")
    print(conf_table.to_string())

sim_summary.to_csv(PROC_DIR / "sim_summary.csv")
sim_summary_test.to_csv(PROC_DIR / "sim_summary_test_half.csv")
conf_table.to_csv(PROC_DIR / "sim_conference_standings.csv")