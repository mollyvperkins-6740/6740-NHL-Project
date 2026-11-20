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

from GLOBAL_VARIABLES import MIN_FWD_TOI, MIN_GAME_TOI, SEED, MAX_K, N_LINES, PROC_DIR
from plotting_tools import plot_k_checks, plot_points, plot_memberships, plot_timeline, plot_shared_toi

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
