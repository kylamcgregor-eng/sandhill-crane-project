"""
12_gradientboosting.py  -  Module 5: Gradient Boosting classification.

Reuses the exact train/test split written by 06_naive_bayes.py (nb_dt_train.csv / nb_dt_test.csv:
season labeled from lat_norm, lon_norm, log10_count), so the headline result can be compared, row
for row, against Part 4's AdaBoost model and every other classifier on the site. A validation split
is carved out of the TRAINING rows only (the test set is never touched until the final score) to
choose max_depth and learning_rate honestly. Run 06_naive_bayes.py, 07_decision_trees.py, and
10_adaboost.py first (this script reads adaboost_log.json for the Part 4 comparison).

Writes:
  images/gradientboosting/*.png
  data/clean/gradientboosting_log.json
"""
from __future__ import annotations

import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

import config as C

BLUE, ORANGE, AQUA, GREY, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2", "#7b5ea7"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
SEASONS = ["winter", "spring", "summer", "fall"]
FEATURES = ["lat_norm", "lon_norm", "log10_count"]
RNG = C.RANDOM_SEED

# two tuned settings, per the assignment: tree depth and learning rate
DEPTH_GRID = [2, 3]
LR_GRID = [0.05, 0.1, 0.2]
MAX_ROUNDS = 150
DEPTH_STYLE = {2: "-", 3: "--"}
LR_COLOR = {0.05: GREY, 0.1: AQUA, 0.2: ORANGE}

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "grid.color": GRID,
    "axes.grid": True, "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.bbox": "tight",
})

GDIR = C.FIGS.parent / "gradientboosting"
GDIR.mkdir(parents=True, exist_ok=True)
LOG: dict = {}


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)
    print(f"  saved {folder.name}/{name}.png")


def table_image(df: pd.DataFrame, name: str, folder, title: str, n: int = 8, max_cols: int = 10) -> None:
    d = df.head(n).iloc[:, :max_cols].copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(3)
        d[c] = d[c].astype(str).str.replace(r"\.0$", "", regex=True).str.slice(0, 19)
    headers = ["\n".join(textwrap.wrap(str(c), 18, break_long_words=True)) for c in d.columns]
    fig, ax = plt.subplots(figsize=(min(1.3 * len(d.columns) + 0.5, 14.5), 0.36 * (len(d) + 3.2)))
    ax.axis("off")
    tb = ax.table(cellText=d.values, colLabels=headers, loc="center", cellLoc="left")
    tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.3)
    for (r, _c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_facecolor("#cde2fb"); cell.set_text_props(weight="bold", color=INK)
            cell.set_height(cell.get_height() * 1.9)
    ax.set_title(title, fontsize=10, loc="left", color=INK2)
    save(fig, folder, name)


# ------------------------------------------------------------------ 1. shared split + honest val carve-out
def load_split():
    df_tr = pd.read_csv(C.CLEAN / "nb_dt_train.csv")
    df_te = pd.read_csv(C.CLEAN / "nb_dt_test.csv")
    sample = pd.read_csv(C.CLEAN / "nb_dt_sample.csv")
    table_image(sample, "gb_sample_preview", GDIR,
                "Sample of the labeled season data (nb_dt_sample.csv)")
    table_image(df_tr, "gb_train_preview", GDIR,
                "Training set, first rows (nb_dt_train.csv, shared with Parts 3-4)")
    table_image(df_te, "gb_test_preview", GDIR,
                "Testing set, first rows (nb_dt_test.csv, shared with Parts 3-4)")
    train_sub, val = train_test_split(df_tr, test_size=0.25, random_state=RNG, stratify=df_tr["season"])
    LOG["n_train_full"] = len(df_tr)
    LOG["n_train_sub"] = len(train_sub)
    LOG["n_val"] = len(val)
    LOG["n_test"] = len(df_te)
    print(f"Shared split: {len(df_tr):,} train (-> {len(train_sub):,} train_sub / {len(val):,} val) "
          f"/ {len(df_te):,} test (untouched until the final score)")
    return df_tr, df_te, train_sub, val


# ------------------------------------------------------------------ 2. validation curve across depth x learning rate
def validation_curve(train_sub, val):
    print(f"Sweeping max_depth x learning_rate (up to {MAX_ROUNDS} trees) on the validation split")
    Xtr, ytr = train_sub[FEATURES].to_numpy(), train_sub["season"].to_numpy()
    Xval, yval = val[FEATURES].to_numpy(), val["season"].to_numpy()

    curves = {}
    best = {"depth": None, "lr": None, "n": None, "acc": -1.0}
    for depth in DEPTH_GRID:
        for lr in LR_GRID:
            model = GradientBoostingClassifier(n_estimators=MAX_ROUNDS, max_depth=depth,
                                                learning_rate=lr, random_state=RNG)
            model.fit(Xtr, ytr)
            staged_acc = [accuracy_score(yval, pred) for pred in model.staged_predict(Xval)]
            curves[(depth, lr)] = staged_acc
            peak_round = int(np.argmax(staged_acc)) + 1
            print(f"  max_depth={depth}, learning_rate={lr:>4}: val accuracy peaks at round "
                  f"{peak_round} ({max(staged_acc):.3f}), ends at round {MAX_ROUNDS} ({staged_acc[-1]:.3f})")
            if max(staged_acc) > best["acc"]:
                best = {"depth": depth, "lr": lr, "n": peak_round, "acc": max(staged_acc)}

    print(f"  best combination on the validation split: max_depth={best['depth']}, "
          f"learning_rate={best['lr']}, n_estimators={best['n']} (val accuracy {best['acc']:.3f})")

    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    for (depth, lr), staged_acc in curves.items():
        err = 1 - np.array(staged_acc)
        ax.plot(range(1, MAX_ROUNDS + 1), err, color=LR_COLOR[lr], linestyle=DEPTH_STYLE[depth],
                 lw=1.4, label=f"depth={depth}, lr={lr}")
    ax.scatter([best["n"]], [1 - best["acc"]], color=PURPLE, zorder=5, s=55, edgecolor=INK,
               label=f"chosen: depth={best['depth']}, lr={best['lr']}, rounds={best['n']}")
    ax.set_xlabel("boosting round (n_estimators)"); ax.set_ylabel("validation error (1 - accuracy)")
    ax.set_title("Validation error as trees are added", fontsize=12.5)
    ax.legend(fontsize=7.5, loc="upper right", ncol=2)
    save(fig, GDIR, "gb_validation_curve")

    LOG["validation_curve_rounds"] = list(range(1, MAX_ROUNDS + 1))
    LOG["validation_curve_by_depth_lr"] = {f"depth{d}_lr{lr}": acc for (d, lr), acc in curves.items()}
    LOG["chosen_max_depth"] = best["depth"]
    LOG["chosen_learning_rate"] = best["lr"]
    LOG["chosen_n_estimators"] = best["n"]
    LOG["chosen_val_accuracy"] = float(best["acc"])

    # practical-range check: is the peak sitting right at the MAX_ROUNDS edge (still climbing), or
    # has it already turned over? If the peak round is within 5 of the cap, run one extended check.
    if best["n"] >= MAX_ROUNDS - 5:
        print("  peak sits near the tested edge - running a one-off extended check to 400 rounds")
        model = GradientBoostingClassifier(n_estimators=400, max_depth=best["depth"],
                                            learning_rate=best["lr"], random_state=RNG)
        model.fit(Xtr, ytr)
        ext_acc = [accuracy_score(yval, pred) for pred in model.staged_predict(Xval)]
        ext_peak_round = int(np.argmax(ext_acc)) + 1
        print(f"    extended check: peak at round {ext_peak_round} ({max(ext_acc):.3f})")
        LOG["extended_check_400_rounds_peak_round"] = ext_peak_round
        LOG["extended_check_400_rounds_peak_val_accuracy"] = float(max(ext_acc))
        if max(ext_acc) > best["acc"] + 0.002:
            best["n"] = ext_peak_round
            best["acc"] = float(max(ext_acc))
            print(f"    extended peak is meaningfully better - using n_estimators={best['n']} instead")
            LOG["chosen_n_estimators"] = best["n"]
            LOG["chosen_val_accuracy"] = best["acc"]
    else:
        print(f"  peak round {best['n']} is well inside the tested range ({MAX_ROUNDS}); "
              "no extended check needed")

    # a focused train-vs-validation curve at the chosen depth/lr, run out past the chosen point,
    # to make the "too many trees can overfit" point concrete with real numbers
    model = GradientBoostingClassifier(n_estimators=MAX_ROUNDS, max_depth=best["depth"],
                                        learning_rate=best["lr"], random_state=RNG)
    model.fit(Xtr, ytr)
    train_acc = [accuracy_score(ytr, pred) for pred in model.staged_predict(Xtr)]
    val_acc = curves[(best["depth"], best["lr"])]
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.plot(range(1, MAX_ROUNDS + 1), 1 - np.array(train_acc), color=BLUE, lw=1.6, label="training error")
    ax.plot(range(1, MAX_ROUNDS + 1), 1 - np.array(val_acc), color=ORANGE, lw=1.6, label="validation error")
    ax.axvline(best["n"], color=PURPLE, ls=":", lw=1.3, label=f"chosen round ({best['n']})")
    ax.set_xlabel("boosting round (n_estimators)"); ax.set_ylabel("error (1 - accuracy)")
    ax.set_title(f"Training keeps improving after validation stops\n(depth={best['depth']}, learning_rate={best['lr']})",
                 fontsize=11.5)
    ax.legend(fontsize=9, loc="center right")
    save(fig, GDIR, "gb_train_vs_val_gap")

    gap_at_end = (1 - train_acc[-1]) - (1 - val_acc[-1])
    gap_at_chosen = (1 - train_acc[best["n"] - 1]) - (1 - val_acc[best["n"] - 1])
    print(f"  training-vs-validation error gap at chosen round {best['n']}: {gap_at_chosen:.3f}; "
          f"by round {MAX_ROUNDS} it widens to {gap_at_end:.3f} while validation error stops improving")
    LOG["train_error_at_chosen_round"] = float(1 - train_acc[best["n"] - 1])
    LOG["val_error_at_chosen_round"] = float(1 - val_acc[best["n"] - 1])
    LOG["train_error_at_max_rounds"] = float(1 - train_acc[-1])
    LOG["val_error_at_max_rounds"] = float(1 - val_acc[-1])

    return best["depth"], best["lr"], best["n"]


# ------------------------------------------------------------------ 3. final model, fit on all training rows, scored once on test
def fit_final(df_tr, df_te, best_depth, best_lr, best_n):
    Xtr, ytr = df_tr[FEATURES].to_numpy(), df_tr["season"].to_numpy()
    Xte, yte = df_te[FEATURES].to_numpy(), df_te["season"].to_numpy()

    model = GradientBoostingClassifier(n_estimators=best_n, max_depth=best_depth,
                                        learning_rate=best_lr, random_state=RNG)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    acc = accuracy_score(yte, pred)
    cm = confusion_matrix(yte, pred, labels=SEASONS)
    report = classification_report(yte, pred, labels=SEASONS, output_dict=True, zero_division=0)

    ada_acc = json.load(open(C.CLEAN / "adaboost_log.json"))["final_test_accuracy"]
    dt_acc = json.load(open(C.CLEAN / "decision_trees_log.json"))["tree_accuracies"]["gini_best"]
    print(f"Final Gradient Boosting (depth={best_depth}, lr={best_lr}, n_estimators={best_n}): "
          f"test accuracy = {acc:.3f} vs. Decision Tree's {dt_acc:.3f} ({(acc - dt_acc) * 100:+.1f} points) "
          f"and AdaBoost's {ada_acc:.3f} ({(acc - ada_acc) * 100:+.1f} points), on the identical test rows")

    LOG["final_test_accuracy"] = float(acc)
    LOG["final_confusion_matrix"] = cm.tolist()
    LOG["final_confusion_labels"] = SEASONS
    LOG["final_classification_report"] = report
    LOG["decision_tree_test_accuracy_for_comparison"] = dt_acc
    LOG["adaboost_test_accuracy_for_comparison"] = ada_acc

    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(4)); ax.set_xticklabels(SEASONS, rotation=30, ha="right")
    ax.set_yticks(range(4)); ax.set_yticklabels(SEASONS)
    ax.set_xlabel("predicted season"); ax.set_ylabel("true season")
    ax.set_title(f"Gradient Boosting confusion matrix (test set, accuracy {acc:.1%})", fontsize=12)
    for i in range(4):
        for j in range(4):
            v = cm[i, j]
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                     color="white" if v > cm.max() / 2 else INK, fontsize=10)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="test sightings")
    save(fig, GDIR, "gb_confusion_matrix")

    imp = model.feature_importances_
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.barh(np.array(FEATURES)[order], imp[order], color=AQUA)
    ax.set_xlabel("relative importance")
    ax.set_title("Gradient Boosting feature importance", fontsize=12)
    save(fig, GDIR, "gb_feature_importance")
    LOG["feature_importance"] = dict(zip(FEATURES, imp.tolist()))

    return model


def main():
    df_tr, df_te, train_sub, val = load_split()
    best_depth, best_lr, best_n = validation_curve(train_sub, val)
    fit_final(df_tr, df_te, best_depth, best_lr, best_n)
    with open(C.CLEAN / "gradientboosting_log.json", "w") as f:
        json.dump(LOG, f, indent=2, default=str)
    print("done -> data/clean/gradientboosting_log.json")


if __name__ == "__main__":
    main()
