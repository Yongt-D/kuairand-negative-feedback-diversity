"""Standalone verification of all statistical invariants and tables in the public repository."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "outputs" / "review_round2"
R3 = ROOT / "outputs" / "review_round3"


def main() -> None:
    analysis = json.loads((R2 / "review_round2_analysis.json").read_text(encoding="utf-8"))
    extension = json.loads((R2 / "review_round2_inference_extensions.json").read_text(encoding="utf-8"))
    pairs = pl.read_parquet(R2 / "round2_calendar_primary_pairs.parquet")
    r = json.loads((R3 / "review_round3_analysis.json").read_text(encoding="utf-8"))

    specs = {x["name"]: x for x in analysis["specifications"]}
    div = {x["outcome"]: x for x in r["diversity"]}
    th = {x["rule"]: x for x in r["threshold_sensitivity"]}

    ev_pre = float(pairs["event_pre_record_share"].mean())
    ev_post = float(pairs["event_post_record_share"].mean())
    tau = float(pairs["pair_effect_delta_record_share"].mean())

    checks = {
        "current_design_reproduced": abs(specs["current_reconstructed"]["primary_record_weighted"]["estimate"] + 0.016451203323425784) < 1e-12,
        "calendar_calipers_complete": all(f"caliper_{h}h" in specs for h in (2, 6, 12, 24, 72)),
        "calendar_primary_has_169_unique_users": pairs.height == 169 and pairs["user_id"].n_unique() == 169,
        "calendar_primary_within_24_hours": bool((pairs["time_gap_hours"] <= 24).all()),
        "calendar_primary_exact_tab": bool((pairs["event_tab"] == pairs["control_tab"]).all()),
        "baseline_and_relative_drop_verified": abs(ev_pre - 0.10489) < 1e-4 and abs(ev_post - 0.08031) < 1e-4 and abs((tau / ev_pre) + 0.2272) < 1e-3,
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
        "round3_analysis_complete": r["status"] == "complete",
        "flow_1000_to_169": r["sample_flow"]["initial_users"] == 1000 and r["sample_flow"]["within_24_hours_and_same_tab"] == 169,
        "flow_feedback_counts": r["raw_window_audit"]["flow_counts"]["users_with_any_feedback_in_analysis_period"] == 220,
        "exact_duplicates_removed_94225": r["raw_window_audit"]["integrity"]["exact_duplicate_rows_removed"] == 94225,
        "standard_only_reanalysis_169_negative": r["standard_only"]["focal"]["n"] == 169 and r["standard_only"]["focal"]["ci95_high"] < 0,
        "control_change_decomposed_114": r["control_selection_decomposition"]["common_user_ids"] == 169 and r["control_selection_decomposition"]["changed_control"] == 114,
        "kernel_negative": r["continuous_weighted_estimator"]["ci95_high"] < 0,
        "nearest_adjusted_null": r["nearest_clock_covariate_adjusted"]["ci95_low"] < 0 < r["nearest_clock_covariate_adjusted"]["ci95_high"],
        "thresholds_and_unknown_negative": all(th[x]["ci95_high"] < 0 for x in ("threshold_0.0", "threshold_0.5", "threshold_0.7", "threshold_0.9", "p50_low_confidence_as_unknown")),
        "fixed20_category_diversity_positive": div["fixed20valid_cat50_entropy"]["ci95_low"] > 0 and div["fixed20valid_cat50_richness"]["ci95_low"] > 0 and div["fixed20valid_cat50_hhi"]["ci95_high"] < 0,
        "creator_and_rarefied_intervals_span_zero": div["fixed20valid_author_richness"]["ci95_low"] < 0 < div["fixed20valid_author_richness"]["ci95_high"] and div["category_rarefied20"]["ci95_low"] < 0 < div["category_rarefied20"]["ci95_high"],
        "subsampling_four_seeds": len({x["seed"] for x in r["subsampling_monte_carlo_stability"]}) == 4,
        "derived_tables_present": all((ROOT / "tables" / name).is_file() for name in ("table_review_round2_key_specs.csv", "table_review_round2_outcomes.csv", "table_review_round2_event_time.csv", "table_review_round2_index_balance.csv", "table_review_round2_inference.csv")),
    }
    report = {
        "status": "pass" if all(checks.values()) else "fail",
        "passed": sum(checks.values()),
        "total": len(checks),
        "checks": checks,
    }
    print(json.dumps(report, indent=2))
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
