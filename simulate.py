# Steps 6-7: simulate the 2025-26 season under the actual and the optimized forward deployment,
# then rebuild the final Eastern Conference standings and playoff seeding.
#
# Model for one game (regulation only):
#   Bruins goals   = fixed_gf + Poisson( sum over lines of GF/60 x minutes / 60 )
#   Opponent goals = fixed_ga + Poisson( sum over lines of GA/60 x minutes / 60 )
# fixed_gf / fixed_ga are the real regulation goals NOT scored with three Bruins forwards on the ice at 5v5
# (power play, penalty kill, empty net, 4F/3D units). They are held at their real values, so only the
# 5v5 forward minutes change between the two deployments. A game tied after regulation goes to OT/shootout,
# which the Bruins win with probability OT_WIN_PROB.
#
# Both deployments use the same random numbers (inverse-CDF draws from shared uniforms), so the difference
# between them comes from the deployment, not from simulation noise.
#
# Caveats:
# - Line rates are full-season rates, so the training half is in-sample for the optimizer; the test half
#   is reported separately as the honest estimate.
# - The optimizer only maximizes GF. The simulation also models GA by line, so a deployment that gives up
#   more goals against is penalized here even though the optimizer never saw it.
# - Other teams' results against everyone except Boston stay as they really were. Standings tiebreaks
#   use points, then regulation wins; the remaining NHL tiebreakers are broken at random.

import numpy as np
import pandas as pd
from scipy.stats import poisson

from GLOBAL_VARIABLES import N_LINES, N_SIMS, OT_WIN_PROB, SEED, TEAM

LINES = list(range(N_LINES + 1))   # 0 = forwards outside the four modeled lines
SEEDS = ["Div 1", "Div 2", "Div 3", "WC1", "WC2", "Out"]


def line_rates(fwd_all):
    """Full-season 5v5 GF/60 and GA/60 for each GMM line; line 0 is the trios the GMM did not label."""
    lab = fwd_all["gmm_line"].fillna(0).astype(int)
    g = fwd_all.groupby(lab)[["gf", "ga", "toi"]].sum().reindex(LINES, fill_value=0)
    hrs = g["toi"] / 3600
    return pd.DataFrame({"hrs": hrs, "gf60": g["gf"] / hrs, "ga60": g["ga"] / hrs})


def game_inputs(results, fwd_all, opt, rates):
    """One row per game (in date order): fixed non-5v5-forward regulation goals and the Poisson means
    of 5v5 forward GF and GA under the actual ("act") and optimized ("opt") minutes."""
    r = results.set_index("game_id").sort_values("date")
    extra = r["decided_in"].isin(["OT", "SO"])
    won = r["result"] == "W"
    # The OT goal or shootout winner counts as one goal for the winner in the final score
    reg_gf = r["gf"] - (extra & won).astype(int)
    reg_ga = r["ga"] - (extra & ~won).astype(int)
    fwd5 = fwd_all.groupby("game_id")[["gf", "ga"]].sum().reindex(r.index, fill_value=0)

    inp = pd.DataFrame({"date": r["date"], "opponent": r["opponent"],
                        "fixed_gf": reg_gf - fwd5["gf"], "fixed_ga": reg_ga - fwd5["ga"]})
    if (inp[["fixed_gf", "fixed_ga"]] < 0).any().any():
        raise ValueError("More 5v5 forward goals than regulation goals in some game; check the inputs")

    for dep in ("act", "opt"):
        m = (opt.pivot(index="game_id", columns="gmm_line", values=f"{dep}_min")
                .reindex(index=r.index, columns=LINES, fill_value=0).to_numpy())
        inp[f"lam_f_{dep}"] = m @ rates["gf60"].to_numpy() / 60
        inp[f"lam_a_{dep}"] = m @ rates["ga60"].to_numpy() / 60
    inp["split"] = opt.drop_duplicates("game_id").set_index("game_id")["split"].reindex(r.index)
    return inp


def simulate_games(inp, n_sims=N_SIMS, seed=SEED):
    """games x sims arrays of Bruins and opponent points and regulation wins, for each deployment."""
    rng = np.random.default_rng(seed)
    shape = (len(inp), n_sims)
    u_f, u_a = (np.clip(rng.random(shape), 1e-12, 1 - 1e-12) for _ in range(2))
    ot_win = rng.random(shape) < OT_WIN_PROB
    sims = {}
    for dep in ("act", "opt"):
        bos = inp["fixed_gf"].to_numpy()[:, None] + poisson.ppf(u_f, inp[f"lam_f_{dep}"].to_numpy()[:, None])
        opp = inp["fixed_ga"].to_numpy()[:, None] + poisson.ppf(u_a, inp[f"lam_a_{dep}"].to_numpy()[:, None])
        win, tie = bos > opp, bos == opp
        loss = ~win & ~tie
        sims[dep] = {"bos_pts": 2 * win + tie * (1 + ot_win),
                     "opp_pts": 2 * loss + tie * (2 - ot_win),
                     "bos_rw": win.astype(int),
                     "opp_rw": loss.astype(int)}
    return sims


def hold_real(sims, inp, results, keep):
    """Copy of sims with the games in boolean mask `keep` replaced by their real outcomes in every
    simulated season (e.g. keep the training half real and simulate only the held-out half)."""
    r = results.set_index("game_id").loc[inp.index]
    won = (r["result"] == "W").to_numpy()
    extra = r["decided_in"].isin(["OT", "SO"]).to_numpy()
    real = {"bos_pts": np.where(won, 2, np.where(extra, 1, 0)),
            "opp_pts": np.where(won, np.where(extra, 1, 0), 2),
            "bos_rw": (won & ~extra).astype(int),
            "opp_rw": (~won & ~extra).astype(int)}
    out = {}
    for dep, s in sims.items():
        out[dep] = {k: v.copy() for k, v in s.items()}
        for k, v in out[dep].items():
            v[keep] = real[k][keep, None]
    return out


def playoff_seeds(key, division):
    """Seed index into SEEDS for every team in one conference (teams x sims). Higher key ranks higher.
    NHL format: top 3 in each division, then the next 2 best in the conference are the wild cards."""
    same_div = (division[:, None] == division[None, :])[:, :, None]
    beats = key[:, None, :] > key[None, :, :]                 # beats[s, t]: team s ranks above team t
    div_rank = 1 + (beats & same_div).sum(axis=0)
    top3 = div_rank <= 3
    wc_rank = 1 + (beats & ~top3[:, None, :]).sum(axis=0)
    return np.where(top3, div_rank - 1, np.where(wc_rank <= 2, wc_rank + 2, 5))


def season_standings(sims, inp, results, standings, seed=SEED):
    """Rebuild the conference standings in every simulated season.
    Returns (Bruins summary by deployment, mean conference table, the Bruins' real seed)."""
    st = standings.set_index("team")
    conf = st[st["conference"] == st.loc[TEAM, "conference"]]
    teams = conf.index.to_numpy()
    b = int(np.flatnonzero(teams == TEAM)[0])
    division = conf["division"].to_numpy()

    # Points and regulation wins each team really took from its games against the Bruins
    r = results.set_index("game_id").loc[inp.index]
    won = (r["result"] == "W").to_numpy()
    extra = r["decided_in"].isin(["OT", "SO"]).to_numpy()
    opp_real_pts = np.where(won, np.where(extra, 1, 0), 2)
    opp_real_rw = (~won & ~extra).astype(int)
    M = (teams[:, None] == inp["opponent"].to_numpy()[None, :]).astype(int)   # team x game: that team was the opponent
    base_pts = conf["pts"].to_numpy() - M @ opp_real_pts
    base_rw = conf["rw"].to_numpy() - M @ opp_real_rw
    base_pts[b] = base_rw[b] = 0                                              # the Bruins' whole season is simulated

    real_seed = SEEDS[playoff_seeds((conf["pts"] + conf["rw"] / 1000).to_numpy()[:, None], division)[b, 0]]

    n_sims = sims["act"]["bos_pts"].shape[1]
    jitter = np.random.default_rng(seed + 1).random((len(teams), n_sims)) * 1e-6
    rows, mean_pts = [], {}
    for dep, label in (("act", "Actual deployment"), ("opt", "Optimized deployment")):
        s = sims[dep]
        pts = base_pts[:, None] + M @ s["opp_pts"]
        rw = base_rw[:, None] + M @ s["opp_rw"]
        pts[b] = s["bos_pts"].sum(axis=0)
        rw[b] = s["bos_rw"].sum(axis=0)
        seeds = playoff_seeds(pts + rw / 1000 + jitter, division)

        dist = np.bincount(seeds[b], minlength=len(SEEDS)) / n_sims
        rows.append({"deployment": label, "pts_mean": pts[b].mean(), "pts_sd": pts[b].std(),
                     "p_playoffs": dist[:5].sum(), "p_top3_div": dist[:3].sum(),
                     **{f"p_{k}": v for k, v in zip(SEEDS, dist)}})
        mean_pts[dep] = pts.mean(axis=1)

    summary = pd.DataFrame(rows).set_index("deployment")
    table = (pd.DataFrame({"division": division, "real_pts": conf["pts"].to_numpy(),
                           "sim_pts_actual": mean_pts["act"], "sim_pts_optimized": mean_pts["opt"]},
                          index=teams)
             .sort_values("sim_pts_optimized", ascending=False))
    table["change"] = table["sim_pts_optimized"] - table["sim_pts_actual"]
    return summary, table.round(1), real_seed
