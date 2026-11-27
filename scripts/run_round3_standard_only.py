"""Rebuild and analyze the focal design after removing all randomized exposures."""
from pathlib import Path
import polars as pl
import build_round2_enhanced_candidates as build

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "review_round3" / "standard_only"

original_load_logs = build.load_logs

def load_standard_logs():
    logs, audit = original_load_logs()
    before = logs.height
    random_rows = int(logs.select(pl.col("is_rand").sum()).item())
    logs = logs.filter(pl.col("is_rand") == 0)
    audit = dict(audit)
    audit["standard_only_reanalysis"] = {
        "combined_rows_before_filter": before,
        "randomized_rows_removed": random_rows,
        "standard_rows_retained": logs.height,
    }
    return logs, audit

build.load_logs = load_standard_logs
build.OUT_DIR = OUT
build.DATA_OUT = ROOT / "data" / "processed" / "kuairand_1k_round3_standard_only_candidates_p50.parquet"
build.main()

import analyze_review_round2 as analysis
analysis.INPUT = build.DATA_OUT
analysis.OUT = OUT / "analysis"
analysis.TABLES = OUT / "tables"
analysis.main()
