"""Run calendar, placebo, index-batch, weighting, and subsampling checks."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "kuairand_1k_round2_candidates_p50.parquet"
OUT = ROOT / "outputs" / "review_round2"
TABLES = ROOT / "tables"
BASE_FEATURES = [
    "pre_same_tag_share",
    "pre_tag_entropy",
    "pre_unique_tags_log",
    "pre_unique_authors_log",
    "pre_click_rate",
    "pre_like_rate",
    "pre_long_view_rate",
    "pre_watch_ratio",
    "pre_records_per_batch",
]
INDEX_FEATURES = ["index_records", "index_target_share"]
INDEX_FULL_FEATURES = [
    "index_records",
    "index_target_count",
    "index_target_share",
    "index_click_rate",
    "index_like_rate",
    "index_long_view_rate",
    "index_watch_ratio",
]
BASE_WEIGHTS = np.asarray([4.0, 4.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
OUTCOMES = {
    "record_weighted": "pair_effect_delta_record_share",
    "equal_batch_weighted": "pair_effect_delta_equal_batch_share",
    "fixed_20_records": "pair_effect_fixed20_delta_share",
    "fixed_30_records": "pair_effect_fixed30_delta_share",
    "pre_period_placebo": "pair_effect_placebo_delta",
    "record_count_did": "pair_effect_delta_records",
    "truncated_before_repeat": "pair_effect_truncated_delta_share",
}


SPECS = [
    {"name": "current_reconstructed"},
    *[{"name": f"caliper_{hours}h", "caliper": hours} for hours in (2, 6, 12, 24, 72)],
    {"name": "caliper_24h_exact_tab", "caliper": 24, "exact_tab": True},
    {"name": "caliper_24h_exact_tab_timeblock6", "caliper": 24, "exact_tab": True, "timeblock": True},
    {"name": "caliper_72h_exact_tab_weekday", "caliper": 72, "exact_tab": True, "weekday": True},
    {"name": "caliper_24h_exact_tab_equal_weights", "caliper": 24, "exact_tab": True, "weights": "equal"},
    {"name": "caliper_24h_exact_tab_category2", "caliper": 24, "exact_tab": True, "weights": "category2"},
    {"name": "caliper_24h_exact_tab_no_time_penalty", "caliper": 24, "exact_tab": True, "time_penalty": 0.0},
    {"name": "caliper_24h_exact_tab_index_balanced", "caliper": 24, "exact_tab": True, "index_features": True},
    {"name": "caliper_24h_exact_tab_index_full", "caliper": 24, "exact_tab": True, "index_features": "full"},
    {"name": "caliper_24h_exact_tab_one_target", "caliper": 24, "exact_tab": True, "one_target": True},
    {
        "name": "caliper_24h_exact_tab_both_one_target",
        "caliper": 24,
        "exact_tab": True,
        "both_one_target": True,
    },
    {
        "name": "caliper_24h_exact_tab_index_one_target",
        "caliper": 24,
        "exact_tab": True,
        "index_features": True,
        "one_target": True,
    },
    {
        "name": "caliper_24h_exact_tab_index_full_both_one_target",
        "caliper": 24,
        "exact_tab": True,
        "index_features": "full",
        "both_one_target": True,
    },
    {"name": "nearest_clock_24h_exact_tab", "caliper": 24, "exact_tab": True, "nearest_clock": True},
]


def finite_mean_ci(values: np.ndarray, repetitions: int = 5000, seed: int = 20260803) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return {"n": int(values.size), "estimate": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions, dtype=float)
    for start in range(0, repetitions, 500):
        size = min(500, repetitions - start)
        sampled = rng.integers(0, values.size, size=(size, values.size))
        draws[start : start + size] = values[sampled].mean(axis=1)
    return {
        "n": int(values.size),
        "estimate": float(values.mean()),
        "standard_error": float(values.std(ddof=1) / np.sqrt(values.size)),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "fixed_match_user_bootstrap_repetitions": repetitions,
    }


def smd(event: np.ndarray, control: np.ndarray) -> float:
    event = np.asarray(event, dtype=float)
    control = np.asarray(control, dtype=float)
    valid = np.isfinite(event) & np.isfinite(control)
    event, control = event[valid], control[valid]
    pooled = np.sqrt((event.var(ddof=1) + control.var(ddof=1)) / 2) if event.size > 1 else float("nan")
    return float((event.mean() - control.mean()) / pooled) if np.isfinite(pooled) and pooled > 0 else 0.0


def summary_distribution(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "minimum": float(values.min()),
        "q25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "q75": float(np.quantile(values, 0.75)),
        "q90": float(np.quantile(values, 0.90)),
        "q95": float(np.quantile(values, 0.95)),
        "maximum": float(values.max()),
    }


@dataclass
class Prepared:
    spec: dict
    features: list[str]
    weights: np.ndarray
    user_ids: np.ndarray
    groups: list[dict]
    pool_sum: np.ndarray
    pool_square: np.ndarray
    pool_n: np.ndarray

    def scale(self, indices: np.ndarray | None = None) -> np.ndarray:
        if indices is None:
            indices = np.arange(len(self.groups))
        total_n = float(self.pool_n[indices].sum())
        total_sum = self.pool_sum[indices].sum(axis=0)
        total_square = self.pool_square[indices].sum(axis=0)
        variance = (total_square - total_sum**2 / total_n) / max(total_n - 1, 1)
        scale = np.sqrt(np.maximum(variance, 0))
        scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
        return scale

    def select(self, scale: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
        if indices is None:
            indices = np.arange(len(self.groups))
        selected = np.empty(len(indices), dtype=int)
        for out_index, group_index in enumerate(indices):
            group = self.groups[int(group_index)]
            if self.spec.get("nearest_clock"):
                chosen = int(np.argmin(group["time_gap"]))
            else:
                difference = (group["control"] - group["event"]) / scale
                distance = np.sqrt(np.sum((difference * self.weights) ** 2, axis=1))
                if not self.spec.get("exact_tab"):
                    distance += 2.0 * group["tab_mismatch"]
                penalty = float(self.spec.get("time_penalty", 0.25))
                distance += penalty * group["batch_gap"] / 20.0
                chosen = int(np.argmin(distance))
            selected[out_index] = int(group["row_id"][chosen])
        return selected


def prepare(frame: pl.DataFrame, spec: dict) -> Prepared:
    filtered = frame
    if spec.get("caliper") is not None:
        filtered = filtered.filter(pl.col("time_gap_hours") <= float(spec["caliper"]))
    if spec.get("exact_tab"):
        filtered = filtered.filter(pl.col("event_tab") == pl.col("control_tab"))
    if spec.get("timeblock"):
        filtered = filtered.filter(pl.col("event_time_block_6h") == pl.col("control_time_block_6h"))
    if spec.get("weekday"):
        filtered = filtered.filter(pl.col("event_weekday") == pl.col("control_weekday"))
    if spec.get("one_target"):
        filtered = filtered.filter(pl.col("control_index_target_count") == 1)
    if spec.get("both_one_target"):
        filtered = filtered.filter((pl.col("event_index_target_count") == 1) & (pl.col("control_index_target_count") == 1))
    if filtered.is_empty():
        raise RuntimeError(f"No candidates for {spec['name']}")
    features = list(BASE_FEATURES)
    if spec.get("index_features") == "full":
        features += INDEX_FULL_FEATURES
    elif spec.get("index_features"):
        features += INDEX_FEATURES
    weight_kind = spec.get("weights", "base")
    if weight_kind == "equal":
        weights = np.ones(len(features))
    elif weight_kind == "category2":
        weights = np.r_[np.asarray([2.0, 2.0, 2.0, 1, 1, 1, 1, 1, 1]), np.ones(len(features) - 9)]
    else:
        weights = np.r_[BASE_WEIGHTS, np.ones(len(features) - 9)]
    groups = []
    sums, squares, counts, user_ids = [], [], [], []
    for group in filtered.sort("user_id", "candidate_number").partition_by("user_id", maintain_order=True):
        event = np.asarray(group.select([f"event_{x}" for x in features]).row(0), dtype=float)
        control = group.select([f"control_{x}" for x in features]).to_numpy().astype(float)
        pool = np.vstack([event, control])
        user_ids.append(int(group["user_id"][0]))
        sums.append(pool.sum(axis=0))
        squares.append((pool**2).sum(axis=0))
        counts.append(pool.shape[0])
        groups.append(
            {
                "event": event,
                "control": control,
                "row_id": group["row_id"].to_numpy().astype(int),
                "time_gap": group["time_gap_hours"].to_numpy().astype(float),
                "batch_gap": group["batch_gap"].to_numpy().astype(float),
                "tab_mismatch": (group["event_tab"].to_numpy() != group["control_tab"].to_numpy()).astype(float),
            }
        )
    return Prepared(
        spec=spec,
        features=features,
        weights=weights,
        user_ids=np.asarray(user_ids),
        groups=groups,
        pool_sum=np.asarray(sums),
        pool_square=np.asarray(squares),
        pool_n=np.asarray(counts),
    )


def selected_frame(frame: pl.DataFrame, prepared: Prepared) -> pl.DataFrame:
    ids = prepared.select(prepared.scale())
    return frame.filter(pl.col("row_id").is_in(ids)).sort("user_id")


def describe_spec(selected: pl.DataFrame, spec: dict) -> dict:
    effect = selected[OUTCOMES["record_weighted"]].to_numpy()
    pre_balance = {
        feature: abs(smd(selected[f"event_{feature}"].to_numpy(), selected[f"control_{feature}"].to_numpy()))
        for feature in BASE_FEATURES
    }
    index_balance = {
        feature: abs(smd(selected[f"event_{feature}"].to_numpy(), selected[f"control_{feature}"].to_numpy()))
        for feature in ["index_records", "index_target_count", "index_target_share", "index_click_rate", "index_like_rate", "index_long_view_rate", "index_watch_ratio"]
    }
    no_repeat = selected.filter(
        (pl.col("event_first_repeat_feedback_lag") == 0)
        & (pl.col("control_first_repeat_feedback_lag") == 0)
    )
    return {
        "name": spec["name"],
        "specification": spec,
        "users": selected.height,
        "same_tab_pairs": int((selected["event_tab"] == selected["control_tab"]).sum()),
        "time_gap_hours": summary_distribution(selected["time_gap_hours"].to_numpy()),
        "primary_record_weighted": finite_mean_ci(effect),
        "no_repeat_record_weighted": finite_mean_ci(no_repeat[OUTCOMES["record_weighted"]].to_numpy()),
        "maximum_pre_absolute_smd": max(pre_balance.values()),
        "pre_absolute_smd": pre_balance,
        "maximum_index_absolute_smd": max(index_balance.values()),
        "index_absolute_smd": index_balance,
    }


def subsampling_inference(
    frame: pl.DataFrame,
    prepared: Prepared,
    selected: pl.DataFrame,
    repetitions: int = 5000,
    seed: int = 20260803,
) -> dict:
    n = len(prepared.groups)
    theta = float(selected[OUTCOMES["record_weighted"]].mean())
    rng = np.random.default_rng(seed)
    results = {}
    effect_by_row = dict(zip(frame["row_id"].to_numpy(), frame[OUTCOMES["record_weighted"]].to_numpy()))
    for power in (0.8, 0.9):
        m = int(round(n**power))
        draws = np.empty(repetitions)
        for repetition in range(repetitions):
            subset = np.sort(rng.choice(n, size=m, replace=False))
            scale = prepared.scale(subset)
            selected_ids = prepared.select(scale, subset)
            draws[repetition] = np.mean([effect_by_row[int(row)] for row in selected_ids])
        centered = np.sqrt(m) * (draws - theta)
        low_q, high_q = np.quantile(centered, [0.025, 0.975])
        results[f"n_power_{power:.1f}"] = {
            "full_n": n,
            "subsample_m": m,
            "repetitions": repetitions,
            "estimate": theta,
            "ci95_low": float(theta - high_q / np.sqrt(n)),
            "ci95_high": float(theta - low_q / np.sqrt(n)),
            "subsample_mean": float(draws.mean()),
        }
    return results


def candidate_mean_estimator(frame: pl.DataFrame) -> dict:
    eligible = frame.filter(
        (pl.col("time_gap_hours") <= 24)
        & (pl.col("event_tab") == pl.col("control_tab"))
    )
    user_effect = eligible.group_by("user_id").agg(
        pl.col(OUTCOMES["record_weighted"]).mean().alias("effect"),
        pl.len().alias("candidates"),
    )
    result = finite_mean_ci(user_effect["effect"].to_numpy(), repetitions=10000, seed=20260804)
    result["estimator"] = "Equal user weight; within each user, equal mean over all eligible <=24 h same-tab historical candidates."
    result["candidate_rows"] = eligible.height
    result["median_candidates_per_user"] = float(user_effect["candidates"].median())
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    frame = pl.read_parquet(INPUT).with_row_index("row_id")
    spec_reports = []
    selected_by_name = {}
    for spec in SPECS:
        prepared = prepare(frame, spec)
        selected = selected_frame(frame, prepared)
        selected_by_name[spec["name"]] = (prepared, selected)
        report = describe_spec(selected, spec)
        spec_reports.append(report)
        print(
            f"{spec['name']}: n={selected.height} estimate={report['primary_record_weighted']['estimate']:.6f} "
            f"CI=[{report['primary_record_weighted']['ci95_low']:.6f},{report['primary_record_weighted']['ci95_high']:.6f}] "
            f"preSMD={report['maximum_pre_absolute_smd']:.3f} indexSMD={report['maximum_index_absolute_smd']:.3f}",
            flush=True,
        )

    primary_name = "caliper_24h_exact_tab_index_balanced"
    primary_prepared, primary = selected_by_name[primary_name]
    primary.write_parquet(OUT / "round2_calendar_primary_pairs.parquet", compression="zstd")
    outcome_reports = {}
    for index, (label, column) in enumerate(OUTCOMES.items()):
        outcome_frame = primary
        if label == "fixed_20_records":
            outcome_frame = primary.filter(pl.col("fixed20_windows_disjoint") == 1)
        elif label == "fixed_30_records":
            outcome_frame = primary.filter(pl.col("fixed30_windows_disjoint") == 1)
        outcome_reports[label] = finite_mean_ci(
            outcome_frame[column].to_numpy(), repetitions=10000, seed=20260805 + index
        )
    no_repeat = primary.filter(
        (pl.col("event_first_repeat_feedback_lag") == 0)
        & (pl.col("control_first_repeat_feedback_lag") == 0)
    )
    outcome_reports["no_repeat_record_weighted"] = finite_mean_ci(
        no_repeat[OUTCOMES["record_weighted"]].to_numpy(), repetitions=10000, seed=20260820
    )

    trajectory = []
    for lag in range(-10, 6):
        if lag == 0:
            continue
        stats = finite_mean_ci(primary[f"pair_lag_{lag:+d}_share"].to_numpy(), repetitions=10000, seed=20260830 + lag)
        trajectory.append({"lag": lag, **stats})
    trajectory_frame = pl.DataFrame(trajectory)
    trajectory_frame.write_csv(TABLES / "table_review_round2_event_time.csv")

    event_first = primary["event_first_repeat_feedback_lag"].to_numpy().astype(int)
    control_first = primary["control_first_repeat_feedback_lag"].to_numpy().astype(int)
    repeat_timing = {
        "event": {str(lag): int((event_first == lag).sum()) for lag in range(0, 6)},
        "control": {str(lag): int((control_first == lag).sum()) for lag in range(0, 6)},
        "definition": "0 means no repeat explicit negative feedback in the next five batches; 1--5 is the first batch containing repeat feedback.",
    }

    subsampling = subsampling_inference(frame, primary_prepared, primary)
    alternative = candidate_mean_estimator(frame)

    spec_table = pl.DataFrame(
        [
            {
                "specification": report["name"],
                "users": report["users"],
                "same_tab_pairs": report["same_tab_pairs"],
                "estimate": report["primary_record_weighted"]["estimate"],
                "ci95_low": report["primary_record_weighted"]["ci95_low"],
                "ci95_high": report["primary_record_weighted"]["ci95_high"],
                "no_repeat_users": report["no_repeat_record_weighted"]["n"],
                "no_repeat_estimate": report["no_repeat_record_weighted"]["estimate"],
                "max_pre_smd": report["maximum_pre_absolute_smd"],
                "max_index_smd": report["maximum_index_absolute_smd"],
                "median_time_gap_hours": report["time_gap_hours"]["median"],
                "max_time_gap_hours": report["time_gap_hours"]["maximum"],
            }
            for report in spec_reports
        ]
    )
    spec_table.write_csv(TABLES / "table_review_round2_matching_specs.csv")
    outcome_table = pl.DataFrame([{"outcome": name, **values} for name, values in outcome_reports.items()])
    outcome_table.write_csv(TABLES / "table_review_round2_outcomes.csv")

    current = selected_by_name["current_reconstructed"][1]
    report = {
        "status": "complete",
        "analysis_protocol": {
            "calendar_calipers_hours": [2, 6, 12, 24, 72],
            "calendar_primary": primary_name,
            "pre_placebo": "record-weighted same-category share in batches -5:-1 minus batches -10:-6, differenced between feedback and control indices",
            "record_weighted": "pool all valid-category records across five batches",
            "equal_batch_weighted": "compute a valid-category same-category share within each batch, then average five batches equally",
            "fixed_records": [20, 30],
            "truncation": "post-period ends immediately before the first repeat-feedback batch; undefined when repeat feedback occurs in batch +1",
        },
        "current_time_gap_distribution": summary_distribution(current["time_gap_hours"].to_numpy()),
        "specifications": spec_reports,
        "calendar_primary_outcomes": outcome_reports,
        "calendar_primary_repeat_feedback_timing": repeat_timing,
        "calendar_primary_subsampling_inference": subsampling,
        "alternative_all_candidate_mean": alternative,
        "outputs": {
            "pairs": str(OUT / "round2_calendar_primary_pairs.parquet"),
            "specification_table": str(TABLES / "table_review_round2_matching_specs.csv"),
            "outcome_table": str(TABLES / "table_review_round2_outcomes.csv"),
            "event_time_table": str(TABLES / "table_review_round2_event_time.csv"),
        },
    }
    (OUT / "review_round2_analysis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({
        "calendar_primary_users": primary.height,
        "calendar_primary_outcomes": outcome_reports,
        "subsampling": subsampling,
        "alternative": alternative,
        "repeat_timing": repeat_timing,
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
