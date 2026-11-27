"""Build the enhanced candidate-level dataset requested in review round 2."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from audit_kuairand_1k_resubmission import ROOT, load_logs
from build_kuairand_1k_primary_pairs import (
    ANALYSIS_START,
    FEATURE_NAMES,
    ISOLATION_BATCHES,
    WINDOW_BATCHES,
    context_features,
    load_video_arrays,
    safe_mean,
)


THRESHOLD = 0.50
OUT_DIR = ROOT / "outputs" / "review_round2"
DATA_OUT = ROOT / "data" / "processed" / "kuairand_1k_round2_candidates_p50.parquet"


def category_share(values: np.ndarray, target: int) -> float:
    valid = values >= 0
    return safe_mean((values[valid] == target).astype(float))


def batch_share(
    batch: int, starts: np.ndarray, stops: np.ndarray, tags: np.ndarray, target: int
) -> float:
    return category_share(tags[int(starts[batch]) : int(stops[batch])], target)


def pooled_share(
    first: int,
    last: int,
    starts: np.ndarray,
    stops: np.ndarray,
    tags: np.ndarray,
    target: int,
) -> float:
    return category_share(tags[int(starts[first]) : int(stops[last])], target)


def equal_batch_share(
    first: int,
    last: int,
    starts: np.ndarray,
    stops: np.ndarray,
    tags: np.ndarray,
    target: int,
) -> float:
    values = np.asarray(
        [batch_share(batch, starts, stops, tags, target) for batch in range(first, last + 1)],
        dtype=float,
    )
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def index_metrics(
    batch: int,
    starts: np.ndarray,
    stops: np.ndarray,
    tags: np.ndarray,
    target: int,
    click: np.ndarray,
    like: np.ndarray,
    long_view: np.ndarray,
    watch_ratio: np.ndarray,
) -> dict[str, float]:
    left, right = int(starts[batch]), int(stops[batch])
    local_tags = tags[left:right]
    valid = local_tags >= 0
    return {
        "index_records": float(right - left),
        "index_valid_category_records": float(valid.sum()),
        "index_target_count": float((local_tags[valid] == target).sum()),
        "index_target_share": category_share(local_tags, target),
        "index_click_rate": safe_mean(click[left:right]),
        "index_like_rate": safe_mean(like[left:right]),
        "index_long_view_rate": safe_mean(long_view[left:right]),
        "index_watch_ratio": safe_mean(watch_ratio[left:right]),
    }


def window_metrics(
    batch: int,
    starts: np.ndarray,
    stops: np.ndarray,
    tags: np.ndarray,
    target: int,
    batch_hate: np.ndarray,
) -> dict[str, float]:
    pre_record = pooled_share(batch - 5, batch - 1, starts, stops, tags, target)
    post_record = pooled_share(batch + 1, batch + 5, starts, stops, tags, target)
    pre_batch = equal_batch_share(batch - 5, batch - 1, starts, stops, tags, target)
    post_batch = equal_batch_share(batch + 1, batch + 5, starts, stops, tags, target)
    far_pre = pooled_share(batch - 10, batch - 6, starts, stops, tags, target)
    near_pre = pre_record
    pre_records = int(starts[batch]) - int(starts[batch - 5])
    post_records = int(stops[batch + 5]) - int(stops[batch])
    first_repeat = 0
    for lag in range(1, 6):
        if batch_hate[batch + lag] > 0:
            first_repeat = lag
            break
    truncated_last = batch + 5 if first_repeat == 0 else batch + first_repeat - 1
    truncated_post = (
        pooled_share(batch + 1, truncated_last, starts, stops, tags, target)
        if truncated_last >= batch + 1
        else float("nan")
    )
    result = {
        "pre_record_share": pre_record,
        "post_record_share": post_record,
        "delta_record_share": post_record - pre_record,
        "pre_equal_batch_share": pre_batch,
        "post_equal_batch_share": post_batch,
        "delta_equal_batch_share": post_batch - pre_batch,
        "far_pre_record_share": far_pre,
        "near_pre_record_share": near_pre,
        "placebo_delta": near_pre - far_pre,
        "pre_records": float(pre_records),
        "post_records": float(post_records),
        "delta_records": float(post_records - pre_records),
        "first_repeat_feedback_lag": float(first_repeat),
        "truncated_post_share": truncated_post,
        "truncated_delta_share": truncated_post - pre_record,
        "truncated_post_batches": float(5 if first_repeat == 0 else max(first_repeat - 1, 0)),
    }
    pre_end = int(starts[batch])
    post_start = int(stops[batch])
    for count in (20, 30):
        if pre_end >= count and post_start + count <= len(tags):
            pre_fixed = category_share(tags[pre_end - count : pre_end], target)
            post_fixed = category_share(tags[post_start : post_start + count], target)
            result[f"fixed{count}_pre_share"] = pre_fixed
            result[f"fixed{count}_post_share"] = post_fixed
            result[f"fixed{count}_delta_share"] = post_fixed - pre_fixed
            result[f"fixed{count}_pre_left"] = float(pre_end - count)
            result[f"fixed{count}_post_right"] = float(post_start + count)
        else:
            for suffix in ("pre_share", "post_share", "delta_share", "pre_left", "post_right"):
                result[f"fixed{count}_{suffix}"] = float("nan")
    for lag in range(-10, 6):
        if lag == 0:
            continue
        result[f"lag_{lag:+d}_share"] = batch_share(batch + lag, starts, stops, tags, target)
        result[f"lag_{lag:+d}_records"] = float(int(stops[batch + lag]) - int(starts[batch + lag]))
    return result


def local_time_fields(time_ms: int, yyyymmdd: int) -> dict[str, int]:
    hour = int((time_ms // 3_600_000 + 8) % 24)
    year, month, day = yyyymmdd // 10000, (yyyymmdd // 100) % 100, yyyymmdd % 100
    return {
        "hour_local": hour,
        "time_block_6h": hour // 6,
        "weekday": date(year, month, day).weekday(),
        "weekend": int(date(year, month, day).weekday() >= 5),
        "date": int(yyyymmdd),
    }


def main() -> None:
    logs, integrity = load_logs()
    author_by_video, tag_by_video = load_video_arrays(THRESHOLD)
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
    rows: list[dict[str, float | int]] = []
    event_count = 0
    exclusion = {"no_event": 0, "future": 0, "invalid_tag": 0, "no_control": 0}

    for user_number, (user_left, user_right) in enumerate(zip(user_boundaries[:-1], user_boundaries[1:])):
        local_times = times[user_left:user_right]
        starts = np.r_[0, np.flatnonzero(local_times[1:] != local_times[:-1]) + 1]
        stops = np.r_[starts[1:], user_right - user_left]
        local_tags = tags[user_left:user_right]
        local_authors = authors[user_left:user_right]
        local_click = click[user_left:user_right]
        local_like = like[user_left:user_right]
        local_long = long_view[user_left:user_right]
        local_watch = watch_ratio[user_left:user_right]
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
            exclusion["no_event"] += 1
            continue
        if event_batch + WINDOW_BATCHES >= len(starts):
            exclusion["future"] += 1
            continue
        event_left = user_left + int(starts[event_batch])
        event_right = user_left + int(stops[event_batch])
        event_hate_local = np.flatnonzero(hate[event_left:event_right] == 1)
        event_index = event_left + int(event_hate_local[0])
        target = int(tags[event_index])
        if target < 0:
            exclusion["invalid_tag"] += 1
            continue
        event_tab = int(tab[event_index])
        event_time = int(times[event_index])
        event_features = context_features(
            event_batch, target, starts, stops, local_tags, local_authors,
            local_click, local_like, local_long, local_watch,
        )
        event_index_metrics = index_metrics(
            event_batch, starts, stops, local_tags, target,
            local_click, local_like, local_long, local_watch,
        )
        event_window = window_metrics(event_batch, starts, stops, local_tags, target, batch_hate)
        event_clock = local_time_fields(event_time, int(batch_dates[event_batch]))
        candidates = 0
        for control_batch in range(ISOLATION_BATCHES, event_batch - 2 * WINDOW_BATCHES):
            if batch_hate[control_batch] != 0:
                continue
            if prefix[control_batch] - prefix[control_batch - ISOLATION_BATCHES] != 0:
                continue
            control_left = user_left + int(starts[control_batch])
            control_right = user_left + int(stops[control_batch])
            exact = np.flatnonzero(tags[control_left:control_right] == target)
            if exact.size == 0:
                continue
            same_tab = exact[tab[control_left:control_right][exact] == event_tab]
            chosen_local = int(same_tab[0] if same_tab.size else exact[0])
            chosen_index = control_left + chosen_local
            control_time = int(times[chosen_index])
            control_features = context_features(
                control_batch, target, starts, stops, local_tags, local_authors,
                local_click, local_like, local_long, local_watch,
            )
            control_index_metrics = index_metrics(
                control_batch, starts, stops, local_tags, target,
                local_click, local_like, local_long, local_watch,
            )
            control_window = window_metrics(control_batch, starts, stops, local_tags, target, batch_hate)
            control_clock = local_time_fields(control_time, int(batch_dates[control_batch]))
            row: dict[str, float | int] = {
                "user_id": int(users[user_left]),
                "candidate_number": candidates,
                "target_tag": target,
                "event_time_ms": event_time,
                "control_time_ms": control_time,
                "event_batch": event_batch,
                "control_batch": control_batch,
                "event_tab": event_tab,
                "control_tab": int(tab[chosen_index]),
                "event_is_rand": int(is_rand[event_index]),
                "batch_gap": event_batch - control_batch,
                "time_gap_hours": (event_time - control_time) / 3_600_000.0,
            }
            for key, value in event_clock.items():
                row[f"event_{key}"] = value
            for key, value in control_clock.items():
                row[f"control_{key}"] = value
            for key in FEATURE_NAMES:
                row[f"event_{key}"] = event_features[key]
                row[f"control_{key}"] = control_features[key]
            for key, value in event_index_metrics.items():
                row[f"event_{key}"] = value
            for key, value in control_index_metrics.items():
                row[f"control_{key}"] = value
            for key, value in event_window.items():
                row[f"event_{key}"] = value
            for key, value in control_window.items():
                row[f"control_{key}"] = value
            for metric in (
                "delta_record_share", "delta_equal_batch_share", "placebo_delta",
                "delta_records", "fixed20_delta_share", "fixed30_delta_share",
                "truncated_delta_share",
            ):
                row[f"pair_effect_{metric}"] = event_window[metric] - control_window[metric]
            row["fixed20_windows_disjoint"] = int(
                control_window["fixed20_post_right"] <= event_window["fixed20_pre_left"]
            )
            row["fixed30_windows_disjoint"] = int(
                control_window["fixed30_post_right"] <= event_window["fixed30_pre_left"]
            )
            for lag in range(-10, 6):
                if lag == 0:
                    continue
                row[f"pair_lag_{lag:+d}_share"] = (
                    event_window[f"lag_{lag:+d}_share"] - control_window[f"lag_{lag:+d}_share"]
                )
            rows.append(row)
            candidates += 1
        if candidates == 0:
            exclusion["no_control"] += 1
            continue
        event_count += 1
        if user_number % 100 == 0:
            print(f"processed_users={user_number} eligible_events={event_count} rows={len(rows)}", flush=True)

    frame = pl.DataFrame(rows).sort("user_id", "candidate_number")
    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(DATA_OUT, compression="zstd")
    report = {
        "status": "complete",
        "threshold": THRESHOLD,
        "candidate_rows": frame.height,
        "eligible_users": frame["user_id"].n_unique(),
        "columns": len(frame.columns),
        "exclusion": exclusion,
        "data_integrity": integrity,
        "output": str(DATA_OUT),
    }
    (OUT_DIR / "enhanced_candidate_build.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
