"""
13_xgboost.py  -  Module 5: XGBoost classification.

Reuses the exact train/test split written by 06_naive_bayes.py (nb_dt_train.csv / nb_dt_test.csv:
season labeled from lat_norm, lon_norm, log10_count), so the headline result stays comparable, row
for row, with every other classifier on the site. A validation split is carved out of the TRAINING
rows only, used both to choose max_depth / learning_rate and to give XGBoost's own early-stopping
mechanism something honest to watch; the test set is never touched until the final, single score.
Run 06_naive_bayes.py, 07_decision_trees.py, 10_adaboost.py, and 12_gradientboosting.py first (this
script reads their log files for the closing comparison table).

A second, supplementary step answers the "XGBoost needs numeric input" Data Prep requirement:
stateProvince (a 62-category text column present in observations_clean.csv but left out of the
NB/DT/AdaBoost/GradientBoosting split) is bucketed to the 9 most common states/provinces plus
"Other" and one-hot encoded, added to the same three numeric features, and an XGBoost model is
refit on the enriched rows to see whether that extra geography helps.

Writes:
  images/xgboost/*.png
  data/clean/xgboost_log.json
"""
from __future__ import annotations

import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

import config as C

BLUE, ORANGE, AQUA, GREY, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2", "#7b5ea7"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
SEASONS = ["winter", "spring", "summer", "fall"]
SEASON_TO_INT = {s: i for i, s in enumerate(SEASONS)}
FEATURES = ["lat_norm", "lon_norm", "log10_count"]
RNG = C.RANDOM_SEED

# two tuned settings, per the assignment: tree depth and learning rate
DEPTH_GRID = [2, 3, 4]
LR_GRID = [0.05, 0.1, 0.2]
MAX_ROUNDS = 500
EARLY_STOP = 20
DEPTH_STYLE = {2: "-", 3: "--", 4: ":"}
LR_COLOR = {0.05: GREY, 0.1: AQUA, 0.2: ORANGE}

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "grid.color": GRID,
    "axes.grid": True, "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.bbox": "tight",
})

XDIR = C.FIGS.parent / "xgboost"
XDIR.mkdir(parents=True, exist_ok=True)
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
    table_image(sample, "xgb_sample_preview", XDIR,
                "Sample of the labeled season data (nb_dt_sample.csv)")
    table_image(df_tr, "xgb_train_preview", XDIR,
                "Training set, first rows (nb_dt_train.csv, shared with Parts 3-5)")
    table_image(df_te, "xgb_test_preview", XDIR,
                "Testing set, first rows (nb_dt_test.csv, shared with Parts 3-5)")
    train_sub, val = train_test_split(df_tr, test_size=0.25, random_state=RNG, stratify=df_tr["season"])
    LOG["n_train_full"] = len(df_tr)
    LOG["n_train_sub"] = len(train_sub)
    LOG["n_val"] = len(val)
    LOG["n_test"] = len(df_te)
    print(f"Shared split: {len(df_tr):,} train (-> {len(train_sub):,} train_sub / {len(val):,} val, "
          f"val doubling as the early-stopping watch set) / {len(df_te):,} test (untouched until the final score)")
    return df_tr, df_te, train_sub, val


# ------------------------------------------------------------------ 2. validation curve across depth x learning rate, with early stopping
def validation_curve(train_sub, val):
    print(f"Sweeping max_depth x learning_rate (up to {MAX_ROUNDS} rounds, early stopping after "
          f"{EARLY_STOP} rounds with no improvement) on the validation split")
    Xtr = train_sub[FEATURES].to_numpy()
    ytr = train_sub["season"].map(SEASON_TO_INT).to_numpy()
    Xval = val[FEATURES].to_numpy()
    yval = val["season"].map(SEASON_TO_INT).to_numpy()

    curves = {}
    best = {"depth": None, "lr": None, "n": None, "acc": -1.0}
    for depth in DEPTH_GRID:
        for lr in LR_GRID:
            model = XGBClassifier(n_estimators=MAX_ROUNDS, max_depth=depth, learning_rate=lr,
                                   early_stopping_rounds=EARLY_STOP, eval_metric="merror",
                                   random_state=RNG, n_jobs=4)
            model.fit(Xtr, ytr, eval_set=[(Xval, yval)], verbose=False)
            merror = model.evals_result()["validation_0"]["merror"]
            acc_curve = 1 - np.array(merror)
            curves[(depth, lr)] = acc_curve
            best_iter = model.best_iteration
            stopped_early = len(merror) < MAX_ROUNDS
            print(f"  max_depth={depth}, learning_rate={lr:>4}: best round {best_iter} "
                  f"(val accuracy {acc_curve[best_iter]:.3f}), "
                  f"{'stopped early at round ' + str(len(merror)) if stopped_early else 'ran the full ' + str(MAX_ROUNDS)}")
            if acc_curve[best_iter] > best["acc"]:
                best = {"depth": depth, "lr": lr, "n": best_iter + 1, "acc": float(acc_curve[best_iter])}

    print(f"  best combination on the validation split: max_depth={best['depth']}, "
          f"learning_rate={best['lr']}, n_estimators={best['n']} (val accuracy {best['acc']:.3f})")

    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    for (depth, lr), acc_curve in curves.items():
        ax.plot(range(1, len(acc_curve) + 1), acc_curve, color=LR_COLOR[lr], linestyle=DEPTH_STYLE[depth],
                 lw=1.4, label=f"depth={depth}, lr={lr}")
    ax.scatter([best["n"]], [best["acc"]], color=PURPLE, zorder=5, s=55, edgecolor=INK,
               label=f"chosen: depth={best['depth']}, lr={best['lr']}, rounds={best['n']}")
    ax.set_xlabel("boosting round"); ax.set_ylabel("validation accuracy")
    ax.set_title("Validation accuracy as settings change\n(each line stops where early stopping ended it)",
                 fontsize=11.5)
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    save(fig, XDIR, "xgb_validation_curve")

    LOG["validation_curve_by_depth_lr"] = {f"depth{d}_lr{lr}": acc.tolist() for (d, lr), acc in curves.items()}
    LOG["chosen_max_depth"] = best["depth"]
    LOG["chosen_learning_rate"] = best["lr"]
    LOG["chosen_n_estimators"] = best["n"]
    LOG["chosen_val_accuracy"] = best["acc"]
    return best["depth"], best["lr"], best["n"]


# ------------------------------------------------------------------ 3. final model, fit on all training rows, scored once on test
def fit_final(df_tr, df_te, best_depth, best_lr, best_n):
    Xtr = df_tr[FEATURES].to_numpy()
    ytr = df_tr["season"].map(SEASON_TO_INT).to_numpy()
    Xte = df_te[FEATURES].to_numpy()
    yte_str = df_te["season"].to_numpy()
    yte = df_te["season"].map(SEASON_TO_INT).to_numpy()

    model = XGBClassifier(n_estimators=best_n, max_depth=best_depth, learning_rate=best_lr,
                           importance_type="gain", random_state=RNG, n_jobs=4)
    model.fit(Xtr, ytr)
    pred_int = model.predict(Xte)
    pred_str = np.array(SEASONS)[pred_int]
    acc = accuracy_score(yte, pred_int)
    cm = confusion_matrix(yte_str, pred_str, labels=SEASONS)
    report = classification_report(yte_str, pred_str, labels=SEASONS, output_dict=True, zero_division=0)

    gb_acc = json.load(open(C.CLEAN / "gradientboosting_log.json"))["final_test_accuracy"]
    ada_acc = json.load(open(C.CLEAN / "adaboost_log.json"))["final_test_accuracy"]
    dt_acc = json.load(open(C.CLEAN / "decision_trees_log.json"))["tree_accuracies"]["gini_best"]
    print(f"Final XGBoost (depth={best_depth}, lr={best_lr}, n_estimators={best_n}): "
          f"test accuracy = {acc:.3f} vs. Decision Tree's {dt_acc:.3f} ({(acc - dt_acc) * 100:+.1f} points), "
          f"Gradient Boosting's {gb_acc:.3f} ({(acc - gb_acc) * 100:+.1f} points), and AdaBoost's {ada_acc:.3f} "
          f"({(acc - ada_acc) * 100:+.1f} points), all on the identical test rows")

    LOG["final_test_accuracy"] = float(acc)
    LOG["final_confusion_matrix"] = cm.tolist()
    LOG["final_confusion_labels"] = SEASONS
    LOG["final_classification_report"] = report
    LOG["decision_tree_test_accuracy_for_comparison"] = dt_acc
    LOG["gradientboosting_test_accuracy_for_comparison"] = gb_acc
    LOG["adaboost_test_accuracy_for_comparison"] = ada_acc

    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    im = ax.imshow(cm, cmap="Purples")
    ax.set_xticks(range(4)); ax.set_xticklabels(SEASONS, rotation=30, ha="right")
    ax.set_yticks(range(4)); ax.set_yticklabels(SEASONS)
    ax.set_xlabel("predicted season"); ax.set_ylabel("true season")
    ax.set_title(f"XGBoost confusion matrix (test set, accuracy {acc:.1%})", fontsize=12)
    for i in range(4):
        for j in range(4):
            v = cm[i, j]
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                     color="white" if v > cm.max() / 2 else INK, fontsize=10)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="test sightings")
    save(fig, XDIR, "xgb_confusion_matrix")

    imp = model.feature_importances_
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.barh(np.array(FEATURES)[order], imp[order], color=PURPLE)
    ax.set_xlabel("relative importance")
    ax.set_title("XGBoost feature importance (gain, on the training rounds)", fontsize=11.5)
    save(fig, XDIR, "xgb_feature_importance")
    LOG["feature_importance_gain"] = dict(zip(FEATURES, imp.tolist()))

    # gain importance only says how much a feature helped split training rows; permutation
    # importance instead shuffles one column of the untouched test set and reports how much
    # accuracy drops, which also says whether the model actually NEEDS that feature to generalize.
    perm = permutation_importance(model, Xte, yte, n_repeats=30, random_state=RNG, scoring="accuracy")
    perm_mean = perm.importances_mean
    perm_std = perm.importances_std
    order_p = np.argsort(perm_mean)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
    axes[0].barh(np.array(FEATURES)[order], imp[order], color=PURPLE)
    axes[0].set_xlabel("share of total gain"); axes[0].set_title("Gain importance\n(training rounds)", fontsize=10.5)
    axes[1].barh(np.array(FEATURES)[order_p], perm_mean[order_p], xerr=perm_std[order_p],
                 color=AQUA, ecolor=INK2, capsize=3)
    axes[1].set_xlabel("drop in test accuracy\nwhen shuffled"); axes[1].set_title("Permutation importance\n(held-out test set)", fontsize=10.5)
    fig.suptitle("Which features did the work: gain vs. permutation importance", fontsize=12, y=1.04)
    fig.tight_layout()
    save(fig, XDIR, "xgb_gain_vs_permutation_importance")
    LOG["feature_importance_permutation_mean"] = dict(zip(FEATURES, perm_mean.tolist()))
    LOG["feature_importance_permutation_std"] = dict(zip(FEATURES, perm_std.tolist()))
    print(f"  gain importance order: {np.array(FEATURES)[order[::-1]].tolist()}")
    print(f"  permutation importance order: {np.array(FEATURES)[order_p[::-1]].tolist()}")

    return model


# ------------------------------------------------------------------ 4. categorical-encoding requirement (supplementary)
TOP_K_STATES = 9


def one_hot_experiment(best_depth, best_lr, best_n):
    print("Supplementary experiment: one-hot encoding stateProvince, added to the same 3 features")
    obs = pd.read_csv(C.F_OBS_CLEAN)
    df = obs[["lat", "lon", "count", "lat_norm", "lon_norm", "log10_count", "season", "stateProvince"]].copy()
    df_tr, df_te = train_test_split(df, test_size=0.2, random_state=RNG, stratify=df["season"])
    df_tr = df_tr.reset_index(drop=True); df_te = df_te.reset_index(drop=True)

    ref_tr = pd.read_csv(C.CLEAN / "nb_dt_train.csv")
    matches = (df_tr["lat"].to_numpy() == ref_tr["lat"].to_numpy()).all() and len(df_tr) == len(ref_tr)
    print(f"  split reproducibility check against nb_dt_train.csv: {'OK, identical rows' if matches else 'MISMATCH'}")
    LOG["one_hot_split_matches_nb_dt"] = bool(matches)

    top_states = df_tr["stateProvince"].value_counts().head(TOP_K_STATES).index.tolist()
    print(f"  top {TOP_K_STATES} states/provinces by training-row count: {top_states}")

    def bucket(s):
        return s.where(s.isin(top_states), "Other")

    tr_bucketed = bucket(df_tr["stateProvince"])
    te_bucketed = bucket(df_te["stateProvince"])
    dummy_cols = sorted(set(top_states) | {"Other"})

    Xtr_state = pd.get_dummies(tr_bucketed).reindex(columns=dummy_cols, fill_value=0)
    Xte_state = pd.get_dummies(te_bucketed).reindex(columns=dummy_cols, fill_value=0)

    preview = pd.concat([df_tr[["stateProvince"]].rename(columns={"stateProvince": "stateProvince (original)"}),
                          Xtr_state], axis=1)
    table_image(preview, "xgb_onehot_preview", XDIR,
                f"stateProvince bucketed to top {TOP_K_STATES} + Other, then one-hot encoded to 0/1 columns",
                max_cols=len(preview.columns))

    enriched_features = FEATURES + dummy_cols
    Xtr_full = pd.concat([df_tr[FEATURES].reset_index(drop=True), Xtr_state.reset_index(drop=True)],
                          axis=1).to_numpy()
    Xte_full = pd.concat([df_te[FEATURES].reset_index(drop=True), Xte_state.reset_index(drop=True)],
                          axis=1).to_numpy()
    ytr = df_tr["season"].map(SEASON_TO_INT).to_numpy()
    yte = df_te["season"].map(SEASON_TO_INT).to_numpy()

    model = XGBClassifier(n_estimators=best_n, max_depth=best_depth, learning_rate=best_lr,
                           random_state=RNG, n_jobs=4)
    model.fit(Xtr_full, ytr)
    acc = accuracy_score(yte, model.predict(Xte_full))
    base_acc = LOG["final_test_accuracy"]
    print(f"  XGBoost with {len(dummy_cols)} one-hot state columns added: test accuracy = {acc:.3f} "
          f"vs. {base_acc:.3f} without them ({(acc - base_acc) * 100:+.1f} points)")

    LOG["one_hot_dummy_columns"] = dummy_cols
    LOG["one_hot_enriched_features"] = enriched_features
    LOG["one_hot_test_accuracy"] = float(acc)


def main():
    df_tr, df_te, train_sub, val = load_split()
    best_depth, best_lr, best_n = validation_curve(train_sub, val)
    fit_final(df_tr, df_te, best_depth, best_lr, best_n)
    one_hot_experiment(best_depth, best_lr, best_n)
    with open(C.CLEAN / "xgboost_log.json", "w") as f:
        json.dump(LOG, f, indent=2, default=str)
    print("done -> data/clean/xgboost_log.json")


if __name__ == "__main__":
    main()
