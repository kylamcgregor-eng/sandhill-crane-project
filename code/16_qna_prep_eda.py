"""
16_qna_prep_eda.py  -  Module 5 prep: two extra EDA figures that let the Introduction's Q&A
subheading answer two of the ten original research questions (Q6 and Q8) with real evidence
instead of leaving them open.

Q6 ("Are more cranes being reported outside the traditional spring window... at the places where
    they have long stopped in spring?") is checked two ways at the four sites with a spring
    staging/stopover role (Platte River - Kearney, Platte River - Rowe Sanctuary, Monte Vista NWR,
    Quivira NWR): the share of RECORD-DAYS that fall in fall/winter, and the share of TOTAL BIRDS
    COUNTED that fall in fall/winter, each compared between 2010-2017 and 2018-2024. These two
    metrics are reported separately because they can move in opposite directions (more occasional
    off-season reports is not the same as more birds showing up off-season).

Q8 ("Which states and provinces receive the largest concentrations of cranes in each season, and
    does that pattern shift from year to year?") is checked by ranking states/provinces within each
    season and era by total crane count, on the full continent-wide sample.

Two more checks (Q2 and Q4) are numeric only, with no new figure, since each reuses a quantity an
existing EDA figure already shows: Q2 reuses fig12_timing_trend's per-year weighted-median spring
arrival day at Kearney and Monte Vista and asks whether it correlates, across years, with that
year's own Feb-Apr mean temperature at the same site; Q4 reuses fig08_latitude_by_week_era's
late-fall latitude shift and asks the same question restricted to the winter season specifically.

Reads data/clean/site_daily_clean.csv and data/clean/observations_clean.csv (both already written
by 02_clean_data.py). Writes images/eda/fig23_spring_sites_offseason_share.png,
images/eda/fig24_state_concentration_by_season_era.png, and data/clean/qna_prep_eda_log.json.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

BLUE, ORANGE, INK, INK2, GRID, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
ERAS = ["2010-2017", "2018-2024"]
SEASONS = ["winter", "spring", "summer", "fall"]
# the four reference sites with a spring staging/stopover role (config.py SITES roles)
SPRING_SITES = ["Platte River - Kearney", "Platte River - Rowe Sanctuary", "Monte Vista NWR", "Quivira NWR"]
OFFSEASON = {"fall", "winter"}
LOG: dict = {}

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 13, "axes.titlelocation": "left", "axes.labelsize": 11,
    "legend.frameon": False,
})


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(C.FIGS / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.png")


# ------------------------------------------------------------------ Q6
def q6_spring_sites_offseason(sd: pd.DataFrame) -> dict:
    sd = sd.copy()
    sd["era"] = np.where(sd["year"] <= 2017, "2010-2017", "2018-2024")
    d = sd[(sd["site"].isin(SPRING_SITES)) & (sd["has_records"] == 1)]

    by_site = {}
    for site in SPRING_SITES:
        ds = d[d["site"] == site]
        row = {}
        for era in ERAS:
            de = ds[ds["era"] == era]
            n_days = len(de)
            n_off = int(de["season"].isin(OFFSEASON).sum())
            row[era] = {"n_record_days": n_days, "n_offseason_days": n_off,
                        "pct_offseason_days": round(100 * n_off / n_days, 1) if n_days else None}
        by_site[site] = row

    pooled = {}
    for era in ERAS:
        de = d[d["era"] == era]
        n_days = len(de)
        n_off = int(de["season"].isin(OFFSEASON).sum())
        total_count = float(de["total_count"].sum())
        off_count = float(de.loc[de["season"].isin(OFFSEASON), "total_count"].sum())
        pooled[era] = {
            "n_record_days": n_days, "n_offseason_days": n_off,
            "pct_offseason_record_days": round(100 * n_off / n_days, 2),
            "pct_offseason_total_count": round(100 * off_count / total_count, 2),
        }

    result = {"by_site_pct_offseason_record_days": by_site, "pooled": pooled}
    print("Q6 - by-site % of record-days that are fall/winter (the 4 spring staging/stopover sites):")
    for site, row in by_site.items():
        print(f"  {site}: {row['2010-2017']['pct_offseason_days']}% -> {row['2018-2024']['pct_offseason_days']}%")
    print("Q6 - pooled across the 4 sites:")
    for era in ERAS:
        p = pooled[era]
        print(f"  {era}: {p['pct_offseason_record_days']}% of record-days, "
              f"{p['pct_offseason_total_count']}% of total birds counted")

    # ---- figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [2.1, 1]})
    ax = axes[0]
    y = np.arange(len(SPRING_SITES))
    h = 0.32
    v1 = [by_site[s]["2010-2017"]["pct_offseason_days"] for s in SPRING_SITES]
    v2 = [by_site[s]["2018-2024"]["pct_offseason_days"] for s in SPRING_SITES]
    ax.barh(y + h / 2, v1, height=h, color=BLUE, label="2010-2017")
    ax.barh(y - h / 2, v2, height=h, color=ORANGE, label="2018-2024")
    ax.set_yticks(y); ax.set_yticklabels([s.replace("Platte River - ", "Platte R. - ") for s in SPRING_SITES])
    ax.set_xlabel("Share of record-days in fall or winter (%)")
    ax.set_title("Record-days outside the spring/summer season,\nby site and era")
    ax.legend(loc="lower right")
    for yi, (a, b) in enumerate(zip(v1, v2)):
        ax.text(a + 1, yi + h / 2, f"{a:.0f}%", va="center", fontsize=9, color=INK2)
        ax.text(b + 1, yi - h / 2, f"{b:.0f}%", va="center", fontsize=9, color=INK2)

    ax2 = axes[1]
    x = np.arange(2)
    rd = [pooled[e]["pct_offseason_record_days"] for e in ERAS]
    tc = [pooled[e]["pct_offseason_total_count"] for e in ERAS]
    w = 0.32
    ax2.bar(x - w / 2, rd, width=w, color="#7b5ea7", label="record-days")
    ax2.bar(x + w / 2, tc, width=w, color="#1baf7a", label="birds counted")
    ax2.set_xticks(x); ax2.set_xticklabels(ERAS, fontsize=9.5)
    ax2.set_ylabel("Share that is fall/winter (%)")
    ax2.set_title("Pooled across the 4 sites:\ndays vs. birds tell different stories")
    ax2.legend(loc="upper left", fontsize=9)
    for xi, (a, b) in enumerate(zip(rd, tc)):
        ax2.text(xi - w / 2, a + 0.6, f"{a:.1f}%", ha="center", fontsize=9, color=INK2)
        ax2.text(xi + w / 2, b + 0.6, f"{b:.1f}%", ha="center", fontsize=9, color=INK2)

    fig.suptitle("Q6 - Off-season reporting at the traditional spring staging/stopover sites",
                 x=0.01, ha="left", fontweight="bold", fontsize=13, y=1.04)
    save(fig, "fig23_spring_sites_offseason_share")
    return result


# ------------------------------------------------------------------ Q8
def q8_state_concentration(obs: pd.DataFrame) -> dict:
    d = obs.dropna(subset=["stateProvince"])
    result = {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4))
    for ax, season in zip(axes.flat, SEASONS):
        ds = d[d["season"] == season]
        tops = {}
        all_states = set()
        for era in ERAS:
            g = ds[ds["era"] == era].groupby("stateProvince")["count"].sum()
            top5 = g.sort_values(ascending=False).head(5)
            share = 100 * top5 / g.sum()
            tops[era] = {"top1_name": str(top5.index[0]), "top1_share_pct": round(float(share.iloc[0]), 1),
                        "top5": {str(k): round(float(v), 1) for k, v in share.items()}}
            all_states |= set(top5.index[:3])
        result[season] = tops
        print(f"Q8 - {season}: top state/province {tops['2010-2017']['top1_name']} "
              f"({tops['2010-2017']['top1_share_pct']}%) -> {tops['2018-2024']['top1_name']} "
              f"({tops['2018-2024']['top1_share_pct']}%)")

        states = sorted(all_states, key=lambda s: -tops["2018-2024"]["top5"].get(s, tops["2010-2017"]["top5"].get(s, 0)))[:5]
        y = np.arange(len(states))
        h = 0.32
        v1 = [tops["2010-2017"]["top5"].get(s, 0) for s in states]
        v2 = [tops["2018-2024"]["top5"].get(s, 0) for s in states]
        ax.barh(y + h / 2, v1, height=h, color=BLUE, label="2010-2017")
        ax.barh(y - h / 2, v2, height=h, color=ORANGE, label="2018-2024")
        ax.set_yticks(y); ax.set_yticklabels(states, fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlabel("Share of that season's cranes counted (%)")
        flip = " (leader changes)" if tops["2010-2017"]["top1_name"] != tops["2018-2024"]["top1_name"] else ""
        ax.set_title(f"{season.capitalize()}{flip}", fontsize=12)
        if ax is axes.flat[0]:
            ax.legend(loc="lower right", fontsize=9)
    fig.suptitle("Q8 - Which states/provinces concentrate each season's cranes, and does the leader change?",
                 x=0.01, ha="left", fontweight="bold", fontsize=13, y=1.01)
    save(fig, "fig24_state_concentration_by_season_era")
    return result


def weighted_median_doy(g: pd.DataFrame) -> float:
    g = g.sort_values("day"); cum = g["total_count"].cumsum()
    return float(g.loc[cum >= cum.iloc[-1] / 2, "day"].iloc[0])


# ------------------------------------------------------------------ Q2
def q2_temp_vs_timing(sd: pd.DataFrame) -> dict:
    """Across years, does a site's own Feb-Apr mean temperature correlate with how early that
    year's spring arrival (the fig12_timing_trend metric) fell at the same site?"""
    result = {}
    for site in ["Platte River - Kearney", "Monte Vista NWR"]:
        d = sd[(sd["site"] == site) & sd["month"].between(2, 4)]
        counted = d[d["total_count"] > 0]
        yrs = counted.groupby("year").filter(lambda g: g["n_records"].sum() >= 10)
        peak_day = yrs.groupby("year").apply(weighted_median_doy, include_groups=False)
        temp = d.groupby("year")["temp_mean_c"].mean()
        both = pd.concat([peak_day.rename("peak_day"), temp.rename("mean_temp")], axis=1).dropna()
        r = float(both["peak_day"].corr(temp.reindex(both.index), method="pearson"))
        rs = float(both["peak_day"].corr(temp.reindex(both.index), method="spearman"))
        result[site] = {"n_years": len(both), "pearson_r": round(r, 3), "spearman_r": round(rs, 3)}
        print(f"Q2 - {site}: peak-day vs. that year's Feb-Apr mean temp, n={len(both)} years, "
              f"Pearson r={r:.3f}, Spearman r={rs:.3f}")
    return result


# ------------------------------------------------------------------ Q4
def q4_winter_latitude(obs: pd.DataFrame) -> dict:
    w = obs[obs["season"] == "winter"]
    result = {}
    for era in ERAS:
        g = w[w["era"] == era]["lat"]
        result[era] = {"n": int(len(g)), "median_lat": round(float(g.median()), 2),
                        "mean_lat": round(float(g.mean()), 2),
                        "pct_above_40n": round(100 * float((g > 40).mean()), 1)}
    print("Q4 - winter report latitude by era:")
    for era in ERAS:
        r = result[era]
        print(f"  {era}: median lat={r['median_lat']}, mean lat={r['mean_lat']}, "
              f"{r['pct_above_40n']}% of winter reports above 40N (n={r['n']})")
    return result


def main():
    sd = pd.read_csv(C.F_SITE_DAILY_CLEAN, parse_dates=["date"])
    obs = pd.read_csv(C.F_OBS_CLEAN, parse_dates=["date"])

    LOG["q2_temp_vs_spring_timing"] = q2_temp_vs_timing(sd)
    LOG["q4_winter_latitude_by_era"] = q4_winter_latitude(obs)
    LOG["q6_spring_sites_offseason"] = q6_spring_sites_offseason(sd)
    LOG["q8_state_concentration"] = q8_state_concentration(obs)

    with open(C.CLEAN / "qna_prep_eda_log.json", "w") as f:
        json.dump(LOG, f, indent=2, default=str)
    print("done -> data/clean/qna_prep_eda_log.json")


if __name__ == "__main__":
    main()
