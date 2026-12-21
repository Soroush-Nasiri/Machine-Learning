"""Compare AdaBoost on clean and noisy training labels."""
from pathlib import Path

import numpy as np
from sklearn.datasets import make_hastie_10_2


OUT = Path(__file__).resolve().parent / "q3_results"
N = 2000
ROUNDS = 5000
DATA_SEED = 1
NOISE_SEED = 42


def boost(X, y, test_y, order):
    """Discrete AdaBoost. Search both polarities and every training midpoint."""
    w = np.full(N, 1 / N)
    score = np.zeros(len(X))
    total_alpha = 0.0
    history = np.empty((ROUNDS, 4))
    for t in range(ROUNDS):
        # For a stump predicting +1 on the left, its weighted correlation
        # with y is twice the signed weight on the left minus the total.
        # Maximising its absolute value also considers the opposite polarity.
        cumulative = np.cumsum((w * y)[order], axis=1)
        corr = 2 * cumulative[:, :-1] - cumulative[:, -1:]
        j, k = np.unravel_index(np.abs(corr).argmax(), corr.shape)
        left, right = order[j, k:k + 2]
        threshold = (X[left, j] + X[right, j]) / 2
        sign = 1 if corr[j, k] >= 0 else -1
        pred = np.where(X[:, j] <= threshold, sign, -sign)
        err = w[pred[:N] != y].sum()
        assert 0 < err < 0.5 and abs(1 - 2 * err - abs(corr[j, k])) < 1e-10
        alpha = 0.5 * np.log((1 - err) / err)
        score += alpha * pred
        total_alpha += alpha
        w *= np.exp(-alpha * y * pred[:N])
        w /= w.sum()
        margin = y * score[:N]
        history[t] = ((margin <= 0).mean(), (test_y * score[N:] <= 0).mean(),
                      np.quantile(margin / total_alpha, 0.05), err)
    return history


def run():
    OUT.mkdir(exist_ok=True)
    X, y = make_hastie_10_2(n_samples=12000, random_state=DATA_SEED)
    order = np.argsort(X[:N].T, axis=1)
    assert np.all(np.diff(np.sort(X[:N], axis=0), axis=0) > 0)
    noisy_y = y[:N].copy()
    flip = np.random.default_rng(NOISE_SEED).choice(N, size=300, replace=False)
    noisy_y[flip] *= -1
    clean = boost(X, y[:N], y[N:], order)
    noisy = boost(X, noisy_y, y[N:], order)
    rounds = np.arange(1, ROUNDS + 1)
    fields = ["round"] + [f"{label}_{metric}" for label in ("clean", "noisy")
                          for metric in ("train", "test", "margin_q05", "stump_error")]
    np.savetxt(OUT / "rounds.csv", np.column_stack((rounds, clean, noisy)),
               delimiter=",", header=",".join(fields), comments="", fmt=["%d"] + ["%.12g"] * 8)
    first = np.flatnonzero(clean[:, 0] == 0)[0]
    best = first + 1 + clean[first + 1:, 1].argmin()
    print("First zero training error, best later test error and final round:")
    for i in (first, best, ROUNDS - 1):
        print(i + 1, "clean", clean[i], "noisy", noisy[i])
    print("Later rounds with lower test error:", (clean[first+1:, 1] < clean[first, 1]).sum())
    return rounds, clean, noisy


def plot(rounds, clean, noisy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    blue, rust, ink = "#155C91", "#B8491E", "#1F3853"
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "text.color": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.labelcolor": ink,
                         "axes.edgecolor": "#A2B2C1", "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.27, 2.03))
    fig.subplots_adjust(left=.077, right=.974, top=.82, bottom=.24, wspace=.32)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEDFE3", linewidth=.55)
        ax.tick_params(length=2.5, pad=3)
        ax.set_xlabel("Boosting round")
    ax = axes[0]
    first = np.flatnonzero(clean[:, 0] == 0)[0]
    best = first + 1 + clean[first + 1:, 1].argmin()
    ax.set_title("1. Test error after the first zero training error", fontsize=8.1,
                 loc="left", weight="bold")
    ax.plot(rounds[first:], clean[first:, 1], color=blue, linewidth=.65)
    ax.axhline(clean[first, 1], color=ink, linestyle="--", linewidth=.85)
    ax.scatter(rounds[[first, best]], clean[[first, best], 1], s=17, color=rust, zorder=4)
    ax.set_xlim(rounds[first]-18, ROUNDS+18)
    ax.set_xticks([rounds[first], 4400, 4600, 4800, ROUNDS])
    ax.set_ylim(.0947, .0996)
    ax.set_yticks([.0955, .0967, clean[first, 1], .0991])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    ax = axes[1]
    ax.set_title("2. Test error on the same clean data", fontsize=8.1,
                 loc="left", weight="bold")
    ax.plot(rounds, clean[:, 1], color=blue, lw=1, label="Clean training labels")
    ax.plot(rounds, noisy[:, 1], color=rust, lw=1, label="15% flipped")
    ax.set_xlim(0, ROUNDS+30)
    ax.set_ylim(.05, .48)
    ax.set_xticks([1, 1000, 2000, 3000, 4000, 5000])
    ax.set_yticks([.1, .2, .3, .4])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="upper right", frameon=False, fontsize=7.6, handlelength=1.5)
    for series, color in [(clean, blue), (noisy, rust)]:
        ax.annotate(f"{series[-1, 1]:.2%}", (ROUNDS, series[-1, 1]),
                    xytext=(-2, 5), textcoords="offset points", color=color,
                    ha="right", weight="bold")
    fig.savefig(OUT / "test_errors.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    plot(*run())
