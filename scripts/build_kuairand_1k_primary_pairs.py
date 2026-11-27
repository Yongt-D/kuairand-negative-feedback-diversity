"""Build a transparent one-event-per-user paired design on KuaiRand-1K."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from audit_kuairand_1k_resubmission import DATA, ROOT, load_logs


ANALYSIS_START = 20220422
ISOLATION_BATCHES = 20
WINDOW_BATCHES = 5
OUTPUT_DIR = ROOT / "outputs" / "resubmission_1k"
FEATURE_NAMES = [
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


def entropy(values: np.ndarray) -> float:
    values = values[values >= 0]
    if values.size == 0:
        return float("nan")
    _, counts = np.unique(values, return_counts=True)
    probabilities = counts / counts.sum()
    return float(-(probabilities * np.log(probabilities)).sum())


def safe_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else float("nan")


def summarize(values: np.ndarray) -> dict[str, float | int]:
    values = values[np.isfinite(values)]
    if not values.size:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "q25": float("nan"), "q75": float("nan")}
    return {
        "n": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
    }


def load_video_arrays(category_threshold: float | None) -> tuple[np.ndarray, np.ndarray]:
    videos = pl.read_csv(
        DATA / "video_features_basic_1k.csv",
        columns=["video_id", "author_id", "tag"],
        schema_overrides={"tag": pl.String},
    ).with_columns(
        pl.col("tag").str.split(",").list.first().cast(pl.Int32, strict=False).fill_null(-1).alias("basic_tag"),
        pl.col("author_id").fill_null(-1).cast(pl.Int64),
    )
    if category_threshold is None:
        videos = videos.with_columns(pl.col("basic_tag").alias("primary_tag"))
    else:
        predicted = pl.read_parquet(
            ROOT / "data" / "processed" / "kuairand_1k_predicted_categories.parquet"
        ).select("video_id", "category_id", "category_prob")
        videos = videos.join(predicted, on="video_id", how="left").with_columns(
            pl.when(
                (pl.col("category_id") >= 0)
                & (pl.col("category_prob") >= category_threshold)
            )
            .then(pl.col("category_id"))
            .otherwise(-1)
            .cast(pl.Int32)
            .alias("primary_tag")
        )
    maximum = int(videos["video_id"].max())
    author = np.full(maximum + 1, -1, dtype=np.int64)
    tag = np.full(maximum + 1, -1, dtype=np.int32)
    ids = videos["video_id"].to_numpy()
    author[ids] = videos["author_id"].to_numpy()
    tag[ids] = videos["primary_tag"].to_numpy()
    return author, tag


def context_features(
    batch: int,
    target_tag: int,
    starts: np.ndarray,
    stops: np.ndarray,
    tag: np.ndarray,
    author: np.ndarray,
    click: np.ndarray,
    like: np.ndarray,
    long_view: np.ndarray,
    watch_ratio: np.ndarray,
) -> dict[str, float]:
    left = int(starts[batch - WINDOW_BATCHES])
    right = int(stops[batch - 1])
    local_tag = tag[left:right]
    local_author = author[left:right]
    valid_tag = local_tag >= 0
    return {
        "pre_same_tag_share": safe_mean((local_tag[valid_tag] == target_tag).astype(float)),
        "pre_tag_entropy": entropy(local_tag),
        "pre_unique_tags_log": float(np.log1p(np.unique(local_tag[local_tag >= 0]).size)),
        "pre_unique_authors_log": float(np.log1p(np.unique(local_author[local_author >= 0]).size)),
        "pre_click_rate": safe_mean(click[left:right]),
        "pre_like_rate": safe_mean(like[left:right]),
        "pre_long_view_rate": safe_mean(long_view[left:right]),
        "pre_watch_ratio": safe_mean(watch_ratio[left:right]),
        "pre_records_per_batch": float((right - left) / WINDOW_BATCHES),
    }


def window_outcomes(
    batch: int,
    target_tag: int,
    starts: np.ndarray,
    stops: np.ndarray,
    tag: np.ndarray,
    author: np.ndarray,
) -> dict[str, float]:
    result: dict[str, float] = {}
    for label, first, last in [
        ("pre", batch - WINDOW_BATCHES, batch - 1),
        ("post", batch + 1, batch + WINDOW_BATCHES),
    ]:
        left = int(starts[first])
        right = int(stops[last])
        local_tag = tag[left:right]
        local_author = author[left:right]
        valid_tag = local_tag >= 0
        valid_author = local_author >= 0
        result[f"{label}_records"] = float(local_tag.size)
        result[f"{label}_valid_category_records"] = float(valid_tag.sum())
        result[f"{label}_category_coverage"] = safe_mean(valid_tag.astype(float))
        result[f"{label}_same_tag_share"] = safe_mean((local_tag[valid_tag] == target_tag).astype(float))
        result[f"{label}_tag_entropy"] = entropy(local_tag)
        result[f"{label}_unique_tags"] = float(np.unique(local_tag[valid_tag]).size)
        result[f"{label}_unique_authors"] = float(np.unique(local_author[valid_author]).size)
        if valid_author.any():
            _, counts = np.unique(local_author[valid_author], return_counts=True)
            shares = counts / counts.sum()
            result[f"{label}_author_hhi"] = float(np.sum(shares**2))
        else:
            result[f"{label}_author_hhi"] = float("nan")
    for metric in ["same_tag_share", "tag_entropy", "unique_tags", "unique_authors", "author_hhi"]:
        result[f"delta_{metric}"] = result[f"post_{metric}"] - result[f"pre_{metric}"]
    return result


def bootstrap_mean(values: np.ndarray, repetitions: int = 20000, seed: int = 20260802) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions, dtype=float)
    n = values.size
    for repetition in range(repetitions):
        draws[repetition] = values[rng.integers(0, n, size=n)].mean()
    return {
        "n_users": int(n),
        "estimate": float(values.mean()),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "bootstrap_repetitions": repetitions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--category-threshold", type=float, default=None,
        help="Use model-predicted first-level categories at this probability threshold; omit for the basic tag feasibility run.",
    )
    args = parser.parse_args()
    category_key = "tag" if args.category_threshold is None else f"predcat_p{int(round(args.category_threshold * 100)):02d}"
    pair_output = ROOT / "data" / "processed" / f"kuairand_1k_primary_pairs_{category_key}_h5.parquet"
    audit_output = OUTPUT_DIR / f"primary_pair_feasibility_{category_key}_h5.json"
    candidate_output = ROOT / "data" / "processed" / f"kuairand_1k_candidate_controls_{category_key}_h5.parquet"
    logs, integrity = load_logs()
    author_by_video, tag_by_video = load_video_arrays(args.category_threshold)

    users = logs["user_id"].to_numpy()
    videos = logs["video_id"].to_numpy()
    dates = logs["date"].to_numpy()
    times = logs["time_ms"].to_numpy()
    hate = logs["is_hate"].to_numpy().astype(np.int8)
    is_rand = logs["is_rand"].to_numpy().astype(np.int8)
    tab = logs["tab"].to_numpy().astype(np.int16)
    click = logs["is_click"].to_numpy().astype(np.float32)
    like = logs["is_like"].to_numpy().astype(np.float32)
    long_view = logs["long_view"].to_numpy().astype(np.float32)
    duration = np.maximum(logs["duration_ms"].to_numpy().astype(np.float32), 1.0)
    watch_ratio = np.clip(logs["play_time_ms"].to_numpy().astype(np.float32) / duration, 0.0, 3.0)
    authors = author_by_video[videos]
    tags = tag_by_video[videos]

    user_boundaries = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1, len(logs)]
    designs: list[dict[str, object]] = []
    excluded = {
        "no_single_hate_isolated_event": 0,
        "insufficient_future_batches": 0,
        "invalid_event_tag": 0,
        "no_exact_tag_historical_control": 0,
    }

    for user_left, user_right in zip(user_boundaries[:-1], user_boundaries[1:]):
        local_times = times[user_left:user_right]
        starts = np.r_[0, np.flatnonzero(local_times[1:] != local_times[:-1]) + 1]
        stops = np.r_[starts[1:], user_right - user_left]
        batch_hate = np.add.reduceat(hate[user_left:user_right], starts)
        batch_dates = dates[user_left + starts]
        prefix = np.r_[0, np.cumsum(batch_hate > 0, dtype=np.int64)]

        event_batch = None
        for batch in np.flatnonzero((batch_dates >= ANALYSIS_START) & (batch_hate == 1)):
            if batch < ISOLATION_BATCHES:
                continue
            if prefix[batch] - prefix[batch - ISOLATION_BATCHES] != 0:
                continue
            event_batch = int(batch)
            break
        if event_batch is None:
            excluded["no_single_hate_isolated_event"] += 1
            continue
        if event_batch + WINDOW_BATCHES >= len(starts):
            excluded["insufficient_future_batches"] += 1
            continue

        event_left = user_left + int(starts[event_batch])
        event_right = user_left + int(stops[event_batch])
        event_local = np.flatnonzero(hate[event_left:event_right] == 1)
        event_index = event_left + int(event_local[0])
        target_tag = int(tags[event_index])
        if target_tag < 0:
            excluded["invalid_event_tag"] += 1
            continue
        event_tab = int(tab[event_index])

        event_features = context_features(
            event_batch,
            target_tag,
            starts,
            stops,
            tags[user_left:user_right],
            authors[user_left:user_right],
            click[user_left:user_right],
            like[user_left:user_right],
            long_view[user_left:user_right],
            watch_ratio[user_left:user_right],
        )
        event_outcome = window_outcomes(
            event_batch,
            target_tag,
            starts,
            stops,
            tags[user_left:user_right],
            authors[user_left:user_right],
        )

        candidates: list[dict[str, object]] = []
        first_candidate = ISOLATION_BATCHES
        last_candidate = event_batch - 2 * WINDOW_BATCHES - 1
        for control_batch in range(first_candidate, last_candidate + 1):
            if batch_hate[control_batch] != 0:
                continue
            if prefix[control_batch] - prefix[control_batch - ISOLATION_BATCHES] != 0:
                continue
            control_left = user_left + int(starts[control_batch])
            control_right = user_left + int(stops[control_batch])
            exact = np.flatnonzero(tags[control_left:control_right] == target_tag)
            if not exact.size:
                continue
            same_tab = exact[tab[control_left:control_right][exact] == event_tab]
            chosen_local = int(same_tab[0] if same_tab.size else exact[0])
            chosen_index = control_left + chosen_local
            candidates.append(
                {
                    "batch": control_batch,
                    "time_ms": int(times[chosen_index]),
                    "tab": int(tab[chosen_index]),
                    "repeat_hate_next_5_batches": int(
                        batch_hate[control_batch + 1 : control_batch + WINDOW_BATCHES + 1].sum()
                    ),
                    "features": context_features(
                        control_batch,
                        target_tag,
                        starts,
                        stops,
                        tags[user_left:user_right],
                        authors[user_left:user_right],
                        click[user_left:user_right],
                        like[user_left:user_right],
                        long_view[user_left:user_right],
                        watch_ratio[user_left:user_right],
                    ),
                    "outcome": window_outcomes(
                        control_batch,
                        target_tag,
                        starts,
                        stops,
                        tags[user_left:user_right],
                        authors[user_left:user_right],
                    ),
                }
            )
        if not candidates:
            excluded["no_exact_tag_historical_control"] += 1
            continue
        designs.append(
            {
                "user_id": int(users[user_left]),
                "target_tag": target_tag,
                "event_batch": event_batch,
                "event_time_ms": int(times[event_index]),
                "event_tab": event_tab,
                "event_is_rand": int(is_rand[event_index]),
                "event_features": event_features,
                "event_outcome": event_outcome,
                "repeat_hate_next_5_batches": int(batch_hate[event_batch + 1 : event_batch + 6].sum()),
                "candidates": candidates,
            }
        )

    feature_pool = []
    for design in designs:
        feature_pool.append([design["event_features"][name] for name in FEATURE_NAMES])
        feature_pool.extend(
            [[candidate["features"][name] for name in FEATURE_NAMES] for candidate in design["candidates"]]
        )
    scale = np.nanstd(np.asarray(feature_pool, dtype=float), axis=0, ddof=1)
    scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
    feature_weights = np.ones(len(FEATURE_NAMES), dtype=float)
    feature_weights[FEATURE_NAMES.index("pre_same_tag_share")] = 4.0
    feature_weights[FEATURE_NAMES.index("pre_tag_entropy")] = 4.0
    feature_weights[FEATURE_NAMES.index("pre_unique_tags_log")] = 2.0

    candidate_rows = []
    for design in designs:
        for candidate_number, candidate in enumerate(design["candidates"]):
            row: dict[str, int | float] = {
                "user_id": design["user_id"],
                "candidate_number": candidate_number,
                "event_tab": design["event_tab"],
                "control_tab": candidate["tab"],
                "batch_gap": design["event_batch"] - candidate["batch"],
                "time_gap_hours": (design["event_time_ms"] - candidate["time_ms"]) / 3_600_000.0,
                "event_repeat_hate_next_5_batches": design["repeat_hate_next_5_batches"],
                "control_repeat_hate_next_5_batches": candidate["repeat_hate_next_5_batches"],
            }
            for name in FEATURE_NAMES:
                row[f"event_{name}"] = design["event_features"][name]
                row[f"control_{name}"] = candidate["features"][name]
            for metric in ["same_tag_share", "tag_entropy", "unique_tags", "unique_authors", "author_hhi"]:
                row[f"pair_effect_{metric}"] = (
                    design["event_outcome"][f"delta_{metric}"]
                    - candidate["outcome"][f"delta_{metric}"]
                )
            candidate_rows.append(row)
    candidate_frame = pl.DataFrame(candidate_rows).sort("user_id", "candidate_number")
    candidate_output.parent.mkdir(parents=True, exist_ok=True)
    candidate_frame.write_parquet(candidate_output, compression="zstd")

    pairs = []
    for design in designs:
        event_vector = np.asarray([design["event_features"][name] for name in FEATURE_NAMES], dtype=float)
        best = None
        best_distance = float("inf")
        for candidate in design["candidates"]:
            control_vector = np.asarray([candidate["features"][name] for name in FEATURE_NAMES], dtype=float)
            distance = float(np.sqrt(np.nansum((((control_vector - event_vector) / scale) * feature_weights) ** 2)))
            if candidate["tab"] != design["event_tab"]:
                distance += 2.0
            distance += 0.25 * abs(design["event_batch"] - candidate["batch"]) / ISOLATION_BATCHES
            if distance < best_distance:
                best_distance = distance
                best = candidate
        assert best is not None
        row: dict[str, int | float] = {
            "user_id": design["user_id"],
            "target_tag": design["target_tag"],
            "event_time_ms": design["event_time_ms"],
            "control_time_ms": best["time_ms"],
            "event_is_rand": design["event_is_rand"],
            "event_tab": design["event_tab"],
            "control_tab": best["tab"],
            "batch_gap": design["event_batch"] - best["batch"],
            "time_gap_hours": (design["event_time_ms"] - best["time_ms"]) / 3_600_000.0,
            "match_distance": best_distance,
            "event_repeat_hate_next_5_batches": design["repeat_hate_next_5_batches"],
            "control_repeat_hate_next_5_batches": best["repeat_hate_next_5_batches"],
            "candidate_controls": len(design["candidates"]),
        }
        for name in FEATURE_NAMES:
            row[f"event_{name}"] = design["event_features"][name]
            row[f"control_{name}"] = best["features"][name]
        for name, value in design["event_outcome"].items():
            row[f"event_{name}"] = value
        for name, value in best["outcome"].items():
            row[f"control_{name}"] = value
        for metric in ["same_tag_share", "tag_entropy", "unique_tags", "unique_authors", "author_hhi"]:
            row[f"pair_effect_{metric}"] = (
                row[f"event_delta_{metric}"] - row[f"control_delta_{metric}"]
            )
        pairs.append(row)

    pair_frame = pl.DataFrame(pairs).sort("user_id")
    pair_output.parent.mkdir(parents=True, exist_ok=True)
    pair_frame.write_parquet(pair_output, compression="zstd")

    balance = {}
    for name in FEATURE_NAMES:
        treated = pair_frame[f"event_{name}"].to_numpy()
        control = pair_frame[f"control_{name}"].to_numpy()
        pooled = np.sqrt((np.nanvar(treated, ddof=1) + np.nanvar(control, ddof=1)) / 2)
        balance[name] = float((np.nanmean(treated) - np.nanmean(control)) / pooled) if pooled > 0 else 0.0

    effects = {}
    for metric in ["same_tag_share", "tag_entropy", "unique_tags", "unique_authors", "author_hhi"]:
        effects[metric] = bootstrap_mean(pair_frame[f"pair_effect_{metric}"].to_numpy())

    no_repeat = pair_frame.filter(
        (pl.col("event_repeat_hate_next_5_batches") == 0)
        & (pl.col("control_repeat_hate_next_5_batches") == 0)
    )
    no_repeat_effects = {
        metric: bootstrap_mean(no_repeat[f"pair_effect_{metric}"].to_numpy())
        for metric in ["same_tag_share", "tag_entropy", "unique_tags", "unique_authors", "author_hhi"]
    }
    report = {
        "status": "preliminary feasibility estimate; not manuscript-ready",
        "dataset": "KuaiRand-1K complete request-batch sequence",
        "window_batches": WINDOW_BATCHES,
        "isolation_batches": ISOLATION_BATCHES,
        "control_pool": "All earlier batches with their own 20-batch washout, exact index-tag availability, and windows disjoint from the event window; no future-feedback criterion is used.",
        "data_integrity": integrity,
        "users_scanned": int(logs["user_id"].n_unique()),
        "paired_users": len(pair_frame),
        "excluded": excluded,
        "event_random_count": int(pair_frame["event_is_rand"].sum()),
        "same_tab_pairs": int((pair_frame["event_tab"] == pair_frame["control_tab"]).sum()),
        "intercurrent_feedback": {
            "event_windows_with_repeat_feedback": int((pair_frame["event_repeat_hate_next_5_batches"] > 0).sum()),
            "control_windows_with_repeat_feedback": int((pair_frame["control_repeat_hate_next_5_batches"] > 0).sum()),
            "pairs_without_repeat_feedback_in_either_window": len(no_repeat),
            "no_repeat_sensitivity": no_repeat_effects,
        },
        "candidate_controls_per_user": summarize(pair_frame["candidate_controls"].to_numpy().astype(float)),
        "batch_gap": summarize(pair_frame["batch_gap"].to_numpy().astype(float)),
        "time_gap_hours": summarize(pair_frame["time_gap_hours"].to_numpy().astype(float)),
        "absolute_smd": {name: abs(value) for name, value in balance.items()},
        "maximum_absolute_smd": max(abs(value) for value in balance.values()),
        "paired_difference_in_differences": effects,
        "category_source": "KuaiRand basic tag" if args.category_threshold is None else "supplementary model-predicted first-level category",
        "category_probability_threshold": args.category_threshold,
        "measurement_note": "Predicted categories are measurements with uncertainty; results across prespecified thresholds must be interpreted jointly.",
        "output": str(pair_output),
        "candidate_output": str(candidate_output),
        "matching_feature_scale": dict(zip(FEATURE_NAMES, scale.tolist())),
        "matching_feature_weights": dict(zip(FEATURE_NAMES, feature_weights.tolist())),
        "matching_rule": "Weighted standardized Euclidean distance plus a tab mismatch penalty of 2 and a batch-gap penalty of 0.25 per 20 batches.",
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audit_output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
