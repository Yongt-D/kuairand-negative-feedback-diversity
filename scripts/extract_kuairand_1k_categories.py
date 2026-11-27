"""Extract probability-bearing predicted categories for KuaiRand-1K videos."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from audit_kuairand_1k_resubmission import DATA, ROOT, load_logs


SOURCE = ROOT / "data" / "raw" / "kuairand_video_categories.csv"
OUTPUT = ROOT / "data" / "processed" / "kuairand_1k_predicted_categories.parquet"
AUDIT = ROOT / "outputs" / "resubmission_1k" / "predicted_category_coverage.json"
THRESHOLDS = [0.0, 0.5, 0.7, 0.9]


def main() -> None:
    basic_ids = pl.read_csv(DATA / "video_features_basic_1k.csv", columns=["video_id"])
    maximum = int(basic_ids["video_id"].max())
    categories = (
        pl.scan_csv(SOURCE)
        .select(
            pl.col("final_video_id").cast(pl.Int64).alias("video_id"),
            pl.col("first_level_category_id").cast(pl.Int32, strict=False).alias("category_id"),
            pl.col("first_level_category_name").cast(pl.String).alias("category_name"),
            pl.col("first_level_category_prob").cast(pl.Float32, strict=False).alias("category_prob"),
        )
        .filter(pl.col("video_id") <= maximum)
        .collect(engine="streaming")
        .unique("video_id", keep="first")
    )
    extracted = basic_ids.join(categories, on="video_id", how="left").with_columns(
        pl.col("category_id").fill_null(-124),
        pl.col("category_name").fill_null("UNKNOWN"),
        pl.col("category_prob").fill_null(0.0),
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    extracted.write_parquet(OUTPUT, compression="zstd")

    logs, _ = load_logs()
    exposure = logs.select("video_id").join(
        extracted.select("video_id", "category_id", "category_prob"),
        on="video_id",
        how="left",
    ).with_columns(
        pl.col("category_id").fill_null(-124),
        pl.col("category_prob").fill_null(0.0),
    )

    video_thresholds = {}
    exposure_thresholds = {}
    for threshold in THRESHOLDS:
        video_valid = (pl.col("category_id") >= 0) & (pl.col("category_prob") >= threshold)
        exposure_valid = (pl.col("category_id") >= 0) & (pl.col("category_prob") >= threshold)
        video_count = int(extracted.select(video_valid.sum()).item())
        exposure_count = int(exposure.select(exposure_valid.sum()).item())
        key = f"{threshold:.2f}"
        video_thresholds[key] = {
            "valid_videos": video_count,
            "coverage": video_count / len(extracted),
        }
        exposure_thresholds[key] = {
            "valid_exposures": exposure_count,
            "coverage": exposure_count / len(exposure),
        }

    report = {
        "source": str(SOURCE),
        "output": str(OUTPUT),
        "basic_video_rows": len(basic_ids),
        "matched_category_rows": int(extracted.select(pl.col("category_prob").is_not_null().sum()).item()),
        "unique_predicted_categories": int(extracted.filter(pl.col("category_id") >= 0)["category_id"].n_unique()),
        "video_coverage_by_probability_threshold": video_thresholds,
        "deduplicated_exposure_coverage_by_probability_threshold": exposure_thresholds,
        "note": "Categories are model predictions. Threshold coverage is reported before event selection.",
    }
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
