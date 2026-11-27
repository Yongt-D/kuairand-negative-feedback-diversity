"""Additional co-primary and diagnostic inference for review round 2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from analyze_review_round2 import (
    OUTCOMES,
    ROOT,
    SPECS,
    finite_mean_ci,
    prepare,
    selected_frame,
    smd,
)


INPUT = ROOT / "data" / "processed" / "kuairand_1k_round2_candidates_p50.parquet"
OUT = ROOT / "outputs" / "review_round2"
TABLES = ROOT / "tables"


def t_interval(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(values.size))
    critical = float(stats.t.ppf(0.975, values.size - 1))
    return {"n": int(values.size), "estimate": mean, "standard_error": se, "ci95_low": mean - critical * se, "ci95_high": mean + critical * se}


def subsampling_both(frame: pl.DataFrame, prepared, selected: pl.DataFrame, repetitions: int = 5000) -> dict:
    row_id = frame["row_id"].to_numpy().astype(int)
    effect = frame[OUTCOMES["record_weighted"]].to_numpy()
    clean = (
        (frame["event_first_repeat_feedback_lag"].to_numpy() == 0)
        & (frame["control_first_repeat_feedback_lag"].to_numpy() == 0)
    )
    effect_by_row = dict(zip(row_id, effect))
    clean_by_row = dict(zip(row_id, clean))
    full_effect = selected[OUTCOMES["record_weighted"]].to_numpy()
    full_clean_mask = (
        (selected["event_first_repeat_feedback_lag"].to_numpy() == 0)
        & (selected["control_first_repeat_feedback_lag"].to_numpy() == 0)
    )
    theta_all = float(full_effect.mean())
    theta_clean = float(full_effect[full_clean_mask].mean())
    n = len(prepared.groups)
    rng = np.random.default_rng(20260806)
    report = {}
    for power in (0.8, 0.9):
        m = int(round(n**power))
        all_draws = np.empty(repetitions)
        clean_draws = np.empty(repetitions)
        clean_n = np.empty(repetitions, dtype=int)
        for repetition in range(repetitions):
            subset = np.sort(rng.choice(n, size=m, replace=False))
            ids = prepared.select(prepared.scale(subset), subset)
            values = np.asarray([effect_by_row[int(i)] for i in ids], dtype=float)
            flags = np.asarray([clean_by_row[int(i)] for i in ids], dtype=bool)
            all_draws[repetition] = values.mean()
            clean_draws[repetition] = values[flags].mean()
            clean_n[repetition] = flags.sum()
        result = {"full_n": n, "subsample_m": m, "repetitions": repetitions}
        for label, theta, draws in (("all_feedback_histories", theta_all, all_draws), ("no_repeat_feedback", theta_clean, clean_draws)):
            centered = np.sqrt(m) * (draws - theta)
            low_q, high_q = np.quantile(centered, [0.025, 0.975])
            result[label] = {
                "estimate": theta,
                "ci95_low": float(theta - high_q / np.sqrt(n)),
                "ci95_high": float(theta - low_q / np.sqrt(n)),
                "subsample_mean": float(draws.mean()),
            }
        result["no_repeat_subsample_n_median"] = float(np.median(clean_n))
        result["no_repeat_subsample_n_range"] = [int(clean_n.min()), int(clean_n.max())]
        report[f"n_power_{power:.1f}"] = result
    return report


def candidate_mean(frame: pl.DataFrame, clean_only: bool) -> dict:
    eligible = frame.filter(
        (pl.col("time_gap_hours") <= 24)
        & (pl.col("event_tab") == pl.col("control_tab"))
    )
    if clean_only:
        eligible = eligible.filter(
            (pl.col("event_first_repeat_feedback_lag") == 0)
            & (pl.col("control_first_repeat_feedback_lag") == 0)
        )
    user = eligible.group_by("user_id").agg(
        pl.col(OUTCOMES["record_weighted"]).mean().alias("effect"),
        pl.len().alias("candidates"),
    )
    return {
        **finite_mean_ci(user["effect"].to_numpy(), repetitions=20000, seed=20260807 + int(clean_only)),
        "candidate_rows": eligible.height,
        "median_candidates_per_user": float(user["candidates"].median()),
        "clean_only": clean_only,
    }


def main() -> None:
    frame = pl.read_parquet(INPUT).with_row_index("row_id")
    primary_spec = next(s for s in SPECS if s["name"] == "caliper_24h_exact_tab_index_balanced")
    prepared = prepare(frame, primary_spec)
    selected = selected_frame(frame, prepared)
    clean = selected.filter(
        (pl.col("event_first_repeat_feedback_lag") == 0)
        & (pl.col("control_first_repeat_feedback_lag") == 0)
    )
    lag_columns = [f"pair_lag_{lag:+d}_share" for lag in range(-10, 0)]
    lag_values = selected.select(lag_columns).to_numpy()
    lag_axis = np.arange(-10, 0, dtype=float)
    slopes = np.asarray(
        [np.polyfit(lag_axis[np.isfinite(row)], row[np.isfinite(row)], 1)[0] for row in lag_values],
        dtype=float,
    )
    index_rows = []
    for variable in [
        "index_records", "index_target_count", "index_target_share", "index_click_rate",
        "index_like_rate", "index_long_view_rate", "index_watch_ratio",
    ]:
        event = selected[f"event_{variable}"].to_numpy()
        control = selected[f"control_{variable}"].to_numpy()
        index_rows.append({
            "variable": variable,
            "event_mean": float(np.nanmean(event)),
            "control_mean": float(np.nanmean(control)),
            "absolute_smd": abs(smd(event, control)),
        })
    pl.DataFrame(index_rows).write_csv(TABLES / "table_review_round2_index_balance.csv")

    full_effect = selected[OUTCOMES["record_weighted"]].to_numpy()
    clean_effect = clean[OUTCOMES["record_weighted"]].to_numpy()
    report = {
        "status": "complete",
        "calendar_primary": primary_spec["name"],
        "paired_t_inference": {
            "all_feedback_histories": t_interval(full_effect),
            "no_repeat_feedback": t_interval(clean_effect),
        },
        "subsampling_inference": subsampling_both(frame, prepared, selected),
        "all_candidate_mean": {
            "all_feedback_histories": candidate_mean(frame, False),
            "no_repeat_feedback": candidate_mean(frame, True),
        },
        "pretrend_slope_diagnostic": {
            **finite_mean_ci(slopes, repetitions=20000, seed=20260809),
            "definition": "For each matched pair, OLS slope of the feedback-minus-control same-category-share difference over lags -10 through -1; slopes are averaged across users.",
        },
        "preperiod_placebo": finite_mean_ci(selected[OUTCOMES["pre_period_placebo"]].to_numpy(), repetitions=20000, seed=20260810),
        "index_batch_balance": index_rows,
        "repeat_feedback": {
            "all_pairs": selected.height,
            "no_repeat_pairs": clean.height,
            "event_first_repeat_lag_counts": {
                str(lag): int((selected["event_first_repeat_feedback_lag"] == lag).sum()) for lag in range(0, 6)
            },
            "control_first_repeat_lag_counts": {
                str(lag): int((selected["control_first_repeat_feedback_lag"] == lag).sum()) for lag in range(0, 6)
            },
        },
    }
    (OUT / "review_round2_inference_extensions.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
