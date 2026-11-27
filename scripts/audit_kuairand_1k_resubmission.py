"""Audit KuaiRand-1K for a reject-and-resubmit sequential-log reanalysis."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "KuaiRand-1K" / "KuaiRand-1K" / "data"
OUTPUT = ROOT / "outputs" / "resubmission_1k" / "sequence_audit.json"
ANALYSIS_START = 20220422
PREHISTORY = 20
LOG_COLUMNS = [
    "user_id",
    "video_id",
    "date",
    "hourmin",
    "time_ms",
    "is_click",
    "is_like",
    "is_follow",
    "is_comment",
    "is_forward",
    "is_hate",
    "long_view",
    "play_time_ms",
    "duration_ms",
    "profile_stay_time",
    "comment_stay_time",
    "is_profile_enter",
    "is_rand",
    "tab",
]


def load_logs() -> tuple[pl.DataFrame, dict[str, object]]:
    paths = [
        DATA / "log_standard_4_08_to_4_21_1k.csv",
        DATA / "log_standard_4_22_to_5_08_1k.csv",
        DATA / "log_random_4_22_to_5_08_1k.csv",
    ]
    frames = []
    for source_order, path in enumerate(paths):
        frame = (
            pl.read_csv(path, columns=LOG_COLUMNS)
            .with_row_index("source_row")
            .with_columns(
                pl.lit(path.name).alias("source_file"),
                pl.lit(source_order).cast(pl.Int8).alias("source_order"),
            )
        )
        frames.append(frame)
    raw = pl.concat(frames, how="vertical")
    raw_file_rows = raw.group_by("source_file").len().sort("source_file").to_dicts()

    # Duplicate CSV rows cannot occupy two positions in a consecutive sequence.
    logs = raw.unique(subset=LOG_COLUMNS, keep="first", maintain_order=True)
    file_rows_after_dedup = (
        logs.group_by("source_file").len().sort("source_file").to_dicts()
    )

    tie_summary = (
        logs.group_by(["user_id", "time_ms"])
        .agg(
            pl.len().alias("timestamp_multiplicity"),
            pl.col("source_file").n_unique().alias("source_count"),
        )
        .filter(pl.col("timestamp_multiplicity") > 1)
    )
    nonidentical_same_key = (
        logs.group_by(["user_id", "time_ms", "video_id"])
        .len()
        .filter(pl.col("len") > 1)
        .height
    )
    logs = (
        logs.join(
            tie_summary.select(["user_id", "time_ms", "timestamp_multiplicity"]),
            on=["user_id", "time_ms"],
            how="left",
        )
        .with_columns(pl.col("timestamp_multiplicity").fill_null(1))
        .sort(["user_id", "time_ms", "source_order", "source_row"])
    )
    audit = {
        "raw_file_rows": raw_file_rows,
        "raw_combined_rows": len(raw),
        "exact_duplicate_rows_removed": len(raw) - len(logs),
        "file_rows_after_exact_deduplication": file_rows_after_dedup,
        "deduplicated_combined_rows": len(logs),
        "tied_user_timestamp_groups_after_deduplication": len(tie_summary),
        "rows_in_tied_timestamp_groups": (
            int(tie_summary["timestamp_multiplicity"].sum()) if len(tie_summary) else 0
        ),
        "maximum_timestamp_multiplicity": (
            int(tie_summary["timestamp_multiplicity"].max()) if len(tie_summary) else 1
        ),
        "cross_source_tied_timestamp_groups": (
            int(tie_summary.filter(pl.col("source_count") > 1).height)
            if len(tie_summary)
            else 0
        ),
        "nonidentical_user_time_video_key_groups": int(nonidentical_same_key),
    }
    return logs, audit


def summarize_status(records: list[dict[str, int | float]], status: int) -> dict[str, int | float]:
    subset = [row for row in records if row["treatment"] == status]
    total = len(subset)
    result: dict[str, int | float] = {"eligible_index_records": total}
    for horizon in [1, 5, 10, 20]:
        count = sum(row["future_records"] >= horizon for row in subset)
        result[f"at_least_{horizon}_future_records"] = count
        result[f"prob_at_least_{horizon}"] = count / total if total else float("nan")
    return result


def main() -> None:
    logs, integrity_audit = load_logs()
    user = logs["user_id"].to_numpy()
    video = logs["video_id"].to_numpy()
    date = logs["date"].to_numpy()
    time_ms = logs["time_ms"].to_numpy()
    hate = logs["is_hate"].to_numpy().astype(np.int8)
    is_rand = logs["is_rand"].to_numpy().astype(np.int8)
    timestamp_multiplicity = logs["timestamp_multiplicity"].to_numpy()

    boundaries = np.r_[0, np.flatnonzero(user[1:] != user[:-1]) + 1, len(logs)]
    eligible_records: list[dict[str, int | float]] = []
    treated_events: list[dict[str, int | float]] = []

    for left, right in zip(boundaries[:-1], boundaries[1:]):
        local_hate = hate[left:right]
        local_date = date[left:right]
        local_time = time_ms[left:right]
        local_rand = is_rand[left:right]
        local_multiplicity = timestamp_multiplicity[left:right]
        prefix = np.r_[0, np.cumsum(local_hate, dtype=np.int64)]
        for position in np.flatnonzero(local_date >= ANALYSIS_START):
            if position < PREHISTORY:
                continue
            if prefix[position] - prefix[position - PREHISTORY] != 0:
                continue
            future = right - left - position - 1
            treatment = int(local_hate[position])
            row = {
                "user_id": int(user[left]),
                "position": int(position),
                "treatment": treatment,
                "future_records": int(future),
            }
            eligible_records.append(row)
            if treatment != 1:
                continue

            following_hate = local_hate[position + 1 :]
            event = dict(row)
            event.update(
                {
                    "video_id": int(video[left + position]),
                    "time_ms": int(local_time[position]),
                    "index_is_rand": int(local_rand[position]),
                    "index_timestamp_multiplicity": int(local_multiplicity[position]),
                    "tied_records_next_10": int(
                        np.count_nonzero(local_multiplicity[position + 1 : position + 11] > 1)
                    ),
                    "tied_records_next_20": int(
                        np.count_nonzero(local_multiplicity[position + 1 : position + 21] > 1)
                    ),
                    "repeat_hate_next_10": int(following_hate[:10].sum()),
                    "repeat_hate_next_20": int(following_hate[:20].sum()),
                }
            )
            future_times = local_time[position + 1 :]
            elapsed = future_times - local_time[position]
            for label, milliseconds in [
                ("30m", 30 * 60 * 1000),
                ("2h", 2 * 60 * 60 * 1000),
                ("12h", 12 * 60 * 60 * 1000),
                ("24h", 24 * 60 * 60 * 1000),
            ]:
                event[f"records_within_{label}"] = int(np.count_nonzero(elapsed <= milliseconds))
            for horizon in [1, 5, 10, 20]:
                event[f"elapsed_to_{horizon}_minutes"] = (
                    float(elapsed[horizon - 1] / 60000)
                    if len(elapsed) >= horizon
                    else float("nan")
                )
            treated_events.append(event)

    analysis_mask = date >= ANALYSIS_START
    treated_users = Counter(int(event["user_id"]) for event in treated_events)
    first_event_per_user = {}
    for event in treated_events:
        first_event_per_user.setdefault(event["user_id"], event)

    def finite_summary(field: str, events: list[dict[str, int | float]]) -> dict[str, float | int]:
        values = np.asarray([event[field] for event in events], dtype=float)
        values = values[np.isfinite(values)]
        return {
            "n": int(values.size),
            "median": float(np.median(values)) if values.size else float("nan"),
            "q25": float(np.quantile(values, 0.25)) if values.size else float("nan"),
            "q75": float(np.quantile(values, 0.75)) if values.size else float("nan"),
        }

    report = {
        "dataset": "KuaiRand-1K complete sequential logs",
        "analysis_start_date": ANALYSIS_START,
        "prehistory_isolation_records": PREHISTORY,
        "data_integrity": integrity_audit,
        "users": int(logs["user_id"].n_unique()),
        "videos": int(logs["video_id"].n_unique()),
        "analysis_period_rows": int(analysis_mask.sum()),
        "analysis_period_random_share": float(is_rand[analysis_mask].mean()),
        "analysis_period_hate_events": int(hate[analysis_mask].sum()),
        "eligible_continuation_by_status": {
            "untreated": summarize_status(eligible_records, 0),
            "explicit_negative_feedback": summarize_status(eligible_records, 1),
        },
        "isolated_explicit_feedback": {
            "events": len(treated_events),
            "users": len(treated_users),
            "users_with_multiple_events": sum(count > 1 for count in treated_users.values()),
            "maximum_events_per_user": max(treated_users.values(), default=0),
            "one_first_event_per_user": len(first_event_per_user),
            "index_random_events": sum(event["index_is_rand"] for event in treated_events),
            "index_events_with_tied_timestamp": sum(
                event["index_timestamp_multiplicity"] > 1 for event in treated_events
            ),
            "events_with_any_tied_record_next_10": sum(
                event["tied_records_next_10"] > 0 for event in treated_events
            ),
            "events_with_any_tied_record_next_20": sum(
                event["tied_records_next_20"] > 0 for event in treated_events
            ),
            "at_least_10_future_records": sum(event["future_records"] >= 10 for event in treated_events),
            "at_least_20_future_records": sum(event["future_records"] >= 20 for event in treated_events),
            "any_repeat_hate_next_10": sum(event["repeat_hate_next_10"] > 0 for event in treated_events),
            "any_repeat_hate_next_20": sum(event["repeat_hate_next_20"] > 0 for event in treated_events),
        },
        "elapsed_time_after_isolated_feedback": {
            f"to_{horizon}_record_minutes": finite_summary(
                f"elapsed_to_{horizon}_minutes", treated_events
            )
            for horizon in [1, 5, 10, 20]
        },
        "records_in_clock_windows_after_isolated_feedback": {
            label: finite_summary(f"records_within_{label}", treated_events)
            for label in ["30m", "2h", "12h", "24h"]
        },
        "notes": [
            "Standard and randomized-intervention files were interleaved by user and timestamp.",
            "Fully duplicated original CSV rows were removed before constructing sequences.",
            "Within-source row order is retained; all remaining millisecond timestamp ties are audited.",
            "Events are restricted to the intervention-period dates; the preceding standard-log period supplies prehistory.",
            "This is a feasibility and validity audit, not an effect estimate.",
        ],
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
