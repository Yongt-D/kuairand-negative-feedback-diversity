"""Machine-readable invariants for the second major-revision analysis."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "review_round2"


def main() -> None:
    analysis = json.loads((OUT / "review_round2_analysis.json").read_text(encoding="utf-8"))
    extension = json.loads((OUT / "review_round2_inference_extensions.json").read_text(encoding="utf-8"))
    pairs = pl.read_parquet(OUT / "round2_calendar_primary_pairs.parquet")
    specs = {x["name"]: x for x in analysis["specifications"]}
    checks = {
        "current_design_reproduced": abs(specs["current_reconstructed"]["primary_record_weighted"]["estimate"] + 0.016451203323425784) < 1e-12,
        "calendar_calipers_complete": all(f"caliper_{h}h" in specs for h in (2, 6, 12, 24, 72)),
        "calendar_primary_has_169_unique_users": pairs.height == 169 and pairs["user_id"].n_unique() == 169,
        "calendar_primary_within_24_hours": bool((pairs["time_gap_hours"] <= 24).all()),
        "calendar_primary_exact_tab": bool((pairs["event_tab"] == pairs["control_tab"]).all()),
        "fixed20_analysis_excludes_overlap": analysis["calendar_primary_outcomes"]["fixed_20_records"]["n"] == int((pairs["fixed20_windows_disjoint"] == 1).sum()),
        "fixed30_analysis_excludes_overlap": analysis["calendar_primary_outcomes"]["fixed_30_records"]["n"] == int((pairs["fixed30_windows_disjoint"] == 1).sum()),
        "pre_placebo_interval_contains_zero": analysis["calendar_primary_outcomes"]["pre_period_placebo"]["ci95_low"] < 0 < analysis["calendar_primary_outcomes"]["pre_period_placebo"]["ci95_high"],
        "pretrend_slope_interval_contains_zero": extension["pretrend_slope_diagnostic"]["ci95_low"] < 0 < extension["pretrend_slope_diagnostic"]["ci95_high"],
        "no_repeat_is_co_primary_141": extension["paired_t_inference"]["no_repeat_feedback"]["n"] == 141,
        "record_and_batch_weighted_negative": analysis["calendar_primary_outcomes"]["record_weighted"]["estimate"] < 0 and analysis["calendar_primary_outcomes"]["equal_batch_weighted"]["estimate"] < 0,
        "fixed_record_results_negative": analysis["calendar_primary_outcomes"]["fixed_20_records"]["estimate"] < 0 and analysis["calendar_primary_outcomes"]["fixed_30_records"]["estimate"] < 0,
        "record_count_interval_contains_zero": analysis["calendar_primary_outcomes"]["record_count_did"]["ci95_low"] < 0 < analysis["calendar_primary_outcomes"]["record_count_did"]["ci95_high"],
        "truncated_before_repeat_negative": analysis["calendar_primary_outcomes"]["truncated_before_repeat"]["ci95_high"] < 0,
        "subsampling_all_negative": all(block["all_feedback_histories"]["ci95_high"] < 0 for block in extension["subsampling_inference"].values()),
        "subsampling_clean_negative": all(block["no_repeat_feedback"]["ci95_high"] < 0 for block in extension["subsampling_inference"].values()),
        "all_candidate_mean_negative": extension["all_candidate_mean"]["all_feedback_histories"]["ci95_high"] < 0,
        "nearest_clock_interval_contains_zero": specs["nearest_clock_24h_exact_tab"]["primary_record_weighted"]["ci95_low"] < 0 < specs["nearest_clock_24h_exact_tab"]["primary_record_weighted"]["ci95_high"],
        "new_figures_exist": all((ROOT / "figures" / name).is_file() for name in ("figure1_round2_calendar_matching.pdf", "figure2_round2_diagnostics.pdf")),
        "new_tables_exist": all((ROOT / "tables" / name).is_file() for name in ("table_review_round2_key_specs.csv", "table_review_round2_outcomes.csv", "table_review_round2_event_time.csv", "table_review_round2_index_balance.csv", "table_review_round2_inference.csv")),
    }
    result = {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "passed": sum(checks.values()),
        "total": len(checks),
    }
    (OUT / "review_round2_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
