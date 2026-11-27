"""Create manuscript figures and compact tables for review round 2."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "review_round2"
FIG = ROOT / "figures"
TABLE = ROOT / "tables"


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    specs = pl.read_csv(TABLE / "table_review_round2_matching_specs.csv")
    outcomes = pl.read_csv(TABLE / "table_review_round2_outcomes.csv")
    trajectory = pl.read_csv(TABLE / "table_review_round2_event_time.csv")
    extension = json.loads((OUT / "review_round2_inference_extensions.json").read_text(encoding="utf-8"))

    key_names = [
        "current_reconstructed",
        "caliper_2h",
        "caliper_6h",
        "caliper_12h",
        "caliper_24h",
        "caliper_72h",
        "caliper_24h_exact_tab",
        "caliper_24h_exact_tab_timeblock6",
        "caliper_24h_exact_tab_equal_weights",
        "caliper_24h_exact_tab_index_balanced",
        "caliper_24h_exact_tab_both_one_target",
        "nearest_clock_24h_exact_tab",
    ]
    label = {
        "current_reconstructed": "No clock caliper (original)",
        "caliper_2h": "2 h caliper",
        "caliper_6h": "6 h caliper",
        "caliper_12h": "12 h caliper",
        "caliper_24h": "24 h caliper",
        "caliper_72h": "72 h caliper",
        "caliper_24h_exact_tab": "24 h + exact tab",
        "caliper_24h_exact_tab_timeblock6": "24 h + tab + 6 h block",
        "caliper_24h_exact_tab_equal_weights": "24 h + tab + equal weights",
        "caliper_24h_exact_tab_index_balanced": "24 h + tab + index balance",
        "caliper_24h_exact_tab_both_one_target": "24 h + tab + one target item",
        "nearest_clock_24h_exact_tab": "24 h + tab + nearest clock",
    }
    key = specs.filter(pl.col("specification").is_in(key_names)).with_columns(
        pl.col("specification").replace(label).alias("label"),
        pl.col("specification").replace_strict({name: i for i, name in enumerate(key_names)}).cast(pl.Int64).alias("order"),
    ).sort("order")
    key.write_csv(TABLE / "table_review_round2_key_specs.csv")

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    y = np.arange(key.height)[::-1]
    estimate = key["estimate"].to_numpy()
    low = key["ci95_low"].to_numpy()
    high = key["ci95_high"].to_numpy()
    colors = ["#B24745" if "nearest clock" in value else "#2A6F97" for value in key["label"].to_list()]
    ax.errorbar(estimate, y, xerr=np.vstack([estimate - low, high - estimate]), fmt="none", ecolor="#2A6F97", elinewidth=1.5, capsize=2)
    ax.scatter(estimate, y, c=colors, s=28, zorder=3)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y, [f"{lab} (n={n})" for lab, n in zip(key["label"], key["users"])])
    ax.set_xlabel("Paired change in same-category share")
    ax.set_title("Calendar-time and matching-specification sensitivity")
    ax.grid(axis="x", color="#D8D8D8", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "figure1_round2_calendar_matching.pdf", bbox_inches="tight")
    fig.savefig(FIG / "figure1_round2_calendar_matching.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.5), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    lag = trajectory["lag"].to_numpy()
    est = trajectory["estimate"].to_numpy()
    lo = trajectory["ci95_low"].to_numpy()
    hi = trajectory["ci95_high"].to_numpy()
    ax.errorbar(lag, est, yerr=np.vstack([est - lo, hi - est]), fmt="o-", color="#2A6F97", capsize=2, linewidth=1.2, markersize=4)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="#777777", linewidth=0.8)
    ax.set_xticks(list(range(-10, 0, 2)) + [1, 3, 5])
    ax.set_xlabel("Batch relative to index")
    ax.set_ylabel("Feedback-minus-control category share")
    ax.set_title("A. Batch-level diagnostic")
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.6)

    wanted = [
        "record_weighted",
        "equal_batch_weighted",
        "fixed_20_records",
        "fixed_30_records",
        "truncated_before_repeat",
        "no_repeat_record_weighted",
    ]
    out_labels = {
        "record_weighted": "Record-weighted",
        "equal_batch_weighted": "Equal batch-weighted",
        "fixed_20_records": "Fixed 20 records",
        "fixed_30_records": "Fixed 30 records",
        "truncated_before_repeat": "Before next feedback",
        "no_repeat_record_weighted": "No repeat feedback",
    }
    subset = outcomes.filter(pl.col("outcome").is_in(wanted)).with_columns(
        pl.col("outcome").replace_strict({name: i for i, name in enumerate(wanted)}).cast(pl.Int64).alias("order")
    ).sort("order")
    ax = axes[1]
    y = np.arange(subset.height)[::-1]
    est = subset["estimate"].to_numpy()
    lo = subset["ci95_low"].to_numpy()
    hi = subset["ci95_high"].to_numpy()
    ax.errorbar(est, y, xerr=np.vstack([est - lo, hi - est]), fmt="o", color="#3A7D44", ecolor="#3A7D44", capsize=2)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y, [f"{out_labels[name]} (n={n})" for name, n in zip(subset["outcome"], subset["n"])])
    ax.set_xlabel("Paired change in same-category share")
    ax.set_title("B. Outcome-definition sensitivity")
    ax.grid(axis="x", color="#D8D8D8", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "figure2_round2_diagnostics.pdf", bbox_inches="tight")
    fig.savefig(FIG / "figure2_round2_diagnostics.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    inference_rows = []
    for method, values in extension["paired_t_inference"].items():
        inference_rows.append({"method": f"Paired t: {method}", **values})
    for size, block in extension["subsampling_inference"].items():
        for estimand in ("all_feedback_histories", "no_repeat_feedback"):
            inference_rows.append({"method": f"Subsampling {size}: {estimand}", "n": block["full_n"], **block[estimand]})
    for estimand, values in extension["all_candidate_mean"].items():
        inference_rows.append({"method": f"All-candidate mean: {estimand}", **values})
    pl.DataFrame(inference_rows).write_csv(TABLE / "table_review_round2_inference.csv")
    manifest = {
        "figures": [
            "figures/figure1_round2_calendar_matching.pdf",
            "figures/figure2_round2_diagnostics.pdf",
        ],
        "tables": [
            "tables/table_review_round2_key_specs.csv",
            "tables/table_review_round2_outcomes.csv",
            "tables/table_review_round2_event_time.csv",
            "tables/table_review_round2_index_balance.csv",
            "tables/table_review_round2_inference.csv",
        ],
    }
    (OUT / "review_round2_artifact_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
