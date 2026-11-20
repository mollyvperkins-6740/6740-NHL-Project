import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch
from sklearn.decomposition import PCA

from GLOBAL_VARIABLES import FIG_DIR, MAX_K

# Validated categorical order (blue, orange, aqua, yellow, magenta, green) and a one-hue blue ramp
LINE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#184f95", "#0d366b"])
SURFACE, INK, INK_2, MISSING = "#fcfcfb", "#0b0b0b", "#52514e", "#f0efec"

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
