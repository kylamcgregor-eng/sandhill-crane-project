"""
14_concept_diagrams4.py  -  Explanatory diagrams for the GradientBoosting and XGBoost Overview
sections (Module 5). Illustrate the methods with small synthetic examples, not the project's crane
data (the Results sections on each tab use the real data, built by 12_gradientboosting.py and
13_xgboost.py). Each panel says so in its own title.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C

BLUE, ORANGE, AQUA, GREY, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2", "#7b5ea7"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
GDIR = C.FIGS.parent / "gradientboosting"
XDIR = C.FIGS.parent / "xgboost"
GDIR.mkdir(parents=True, exist_ok=True)
XDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "savefig.bbox": "tight",
})


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)
    print(f"  saved {folder.name}/{name}.png")


# ------------------------------------------------------------------ 1. GradientBoosting: additive model fit to residuals
rng = np.random.default_rng(5612)
x = np.linspace(0, 10, 18)
y_true = 1.4 * np.sin(x) + 0.35 * x + rng.normal(0, 0.35, size=x.size)

# round 1: a shallow first tree, a few flat steps
bins1 = np.array([0, 3.3, 6.6, 10.01])
f1 = np.zeros_like(x)
for lo, hi in zip(bins1[:-1], bins1[1:]):
    m = (x >= lo) & (x < hi)
    f1[m] = y_true[m].mean()
resid1 = y_true - f1

# round 2: a second shallow tree fit to the round-1 residuals (= the negative gradient for squared error)
bins2 = np.array([0, 2.0, 4.5, 7.2, 10.01])
h2 = np.zeros_like(x)
for lo, hi in zip(bins2[:-1], bins2[1:]):
    m = (x >= lo) & (x < hi)
    h2[m] = resid1[m].mean()
lr = 0.8
f2 = f1 + lr * h2

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
ax = axes[0]
ax.scatter(x, y_true, color=BLUE, s=34, zorder=3, label="target y")
ax.step(x, f1, where="mid", color=ORANGE, lw=2.2, zorder=2, label="$F_1(x)$: round-1 tree")
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title("Round 1: a small tree makes a rough first guess $F_1$", fontsize=11)
ax.legend(fontsize=8.8, loc="upper left")

ax = axes[1]
for xi, ri in zip(x, resid1):
    ax.plot([xi, xi], [0, ri], color=GREY, lw=1.3, zorder=1)
ax.scatter(x, resid1, color=PURPLE, s=34, zorder=3, label="residual  $y - F_1$\n(= negative gradient, squared-error loss)")
ax.step(x, h2, where="mid", color=AQUA, lw=2.2, zorder=2, label="$h_2(x)$: round-2 tree, fit to the residual")
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel("x"); ax.set_ylabel("residual")
ax.set_title("Round 2: the next tree is fit to what round 1 got wrong", fontsize=11)
ax.legend(fontsize=8.2, loc="upper left")
fig.tight_layout(rect=[0, 0, 1, 0.86])
fig.suptitle("Gradient boosting builds a running sum $F_m = F_{m-1} + \\mathrm{lr}\\times h_m$,\n"
             "each $h_m$ fit to the residual left behind so far (illustrative example, not project data)",
             x=0.01, y=0.99, ha="left", va="top", fontweight="bold", fontsize=12.2)
save(fig, GDIR, "concept_additive_residuals")

# ------------------------------------------------------------------ 2. GradientBoosting: learning rate and overfitting
rounds = np.arange(1, 161)


def curve(final_train_err, k_train, final_val_err, k_val, best_round):
    tr = 0.5 * np.exp(-rounds / k_train) + final_train_err
    val_before = 0.5 * np.exp(-rounds / k_val) + final_val_err
    val_at_best = 0.5 * np.exp(-best_round / k_val) + final_val_err
    val = np.where(rounds <= best_round, val_before, val_at_best + 0.00028 * (rounds - best_round))
    return tr, val


tr_hi, val_hi = curve(0.03, 14, 0.28, 18, 55)     # high learning rate: fast, overfits early
tr_lo, val_lo = curve(0.10, 55, 0.27, 70, 150)    # low learning rate: slower, keeps improving longer

fig, ax = plt.subplots(figsize=(7.6, 5.0))
ax.plot(rounds, tr_hi, color=ORANGE, lw=2.0, label="training error, high learning rate")
ax.plot(rounds, val_hi, color=ORANGE, lw=2.0, ls="--", label="validation error, high learning rate")
ax.plot(rounds, tr_lo, color=BLUE, lw=2.0, label="training error, low learning rate")
ax.plot(rounds, val_lo, color=BLUE, lw=2.0, ls="--", label="validation error, low learning rate")
ax.axvspan(55, 160, color=ORANGE, alpha=0.07)
ax.annotate("validation error creeps back up:\ntoo many trees at this learning rate,\nthe model is now fitting noise",
            xy=(100, val_hi[99]), xytext=(95, 0.40), fontsize=8.6, color=INK2,
            arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0))
ax.set_xlabel("boosting round (number of trees)"); ax.set_ylabel("error")
ax.set_title("A smaller learning rate shrinks each tree's contribution,\nso it takes more rounds but overfits later "
             "(illustrative example, not project data)", fontsize=11.3)
ax.legend(fontsize=8.4, loc="upper right")
save(fig, GDIR, "concept_learning_rate_overfit")

# ------------------------------------------------------------------ 3. XGBoost: regularized objective
labels = ["Tree A\n(2 leaves, modest weights)", "Tree B\n(8 leaves, extreme weights)"]
loss = [0.62, 0.46]           # Tree B fits the training data better in raw loss...
leaf_penalty = [0.04, 0.16]   # gamma * T (number-of-leaves penalty)
weight_penalty = [0.03, 0.21]  # 0.5 * lambda * sum(leaf weight^2)
objective = [l + p + w for l, p, w in zip(loss, leaf_penalty, weight_penalty)]

fig, ax = plt.subplots(figsize=(7.4, 5.0))
xpos = np.arange(2)
bottom = np.zeros(2)
for vals, color, name in [(loss, BLUE, "training loss"), (leaf_penalty, ORANGE, "leaf-count penalty  $\\gamma T$"),
                           (weight_penalty, PURPLE, "leaf-weight penalty  $\\frac{1}{2}\\lambda\\sum w^2$")]:
    ax.bar(xpos, vals, bottom=bottom, color=color, width=0.5, label=name, edgecolor=INK, linewidth=0.6)
    bottom += np.array(vals)
for i, obj in enumerate(objective):
    ax.text(i, obj + 0.02, f"objective = {obj:.2f}", ha="center", fontsize=9.5, fontweight="bold")
ax.set_xticks(xpos); ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylabel("objective (loss + penalty terms)")
ax.set_title("Tree B fits the training rows better (lower loss alone) but its extra leaves\n"
             "and larger leaf weights cost more penalty, so XGBoost prefers Tree A overall\n"
             "(illustrative example, not project data)", fontsize=10.8)
ax.legend(fontsize=8.6, loc="upper left")
ax.set_ylim(0, 0.95)
save(fig, XDIR, "concept_regularized_objective")

# ------------------------------------------------------------------ 4. XGBoost: early stopping
rounds2 = np.arange(1, 121)
best_round2 = 48
train_err2 = 0.42 * np.exp(-rounds2 / 30) + 0.05
val_before2 = 0.45 * np.exp(-rounds2 / 22) + 0.30
val_at_best2 = 0.45 * np.exp(-best_round2 / 22) + 0.30
val_err2 = np.where(rounds2 <= best_round2, val_before2, val_at_best2 + 0.0010 * (rounds2 - best_round2))

fig, ax = plt.subplots(figsize=(7.6, 5.0))
ax.plot(rounds2, train_err2, color=BLUE, lw=2.0, label="training error")
ax.plot(rounds2, val_err2, color=ORANGE, lw=2.0, label="validation error")
ax.axvline(best_round2, color=PURPLE, ls=":", lw=1.6)
ax.axvline(best_round2 + 20, color=GREY, ls="--", lw=1.3)
ax.annotate("best_iteration\n(lowest validation error)", xy=(best_round2, val_err2[best_round2 - 1]),
            xytext=(best_round2 - 44, 0.52), fontsize=8.8, color=INK2,
            arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.1))
ax.annotate("training stops here:\n20 rounds with no\nvalidation improvement",
            xy=(best_round2 + 20, val_err2[best_round2 + 19]), xytext=(best_round2 + 26, 0.42),
            fontsize=8.8, color=INK2, arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.1))
ax.set_xlabel("boosting round"); ax.set_ylabel("error")
ax.set_title("Early stopping: training keeps adding trees, but the model actually kept\n"
             "is rolled back to the round where the validation set stopped improving\n"
             "(illustrative example, not project data)", fontsize=11)
ax.legend(fontsize=9, loc="upper right")
save(fig, XDIR, "concept_early_stopping")

print("done")
