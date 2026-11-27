"""Verify numerical and manuscript claims for major-revision round 3."""
import json
from pathlib import Path
import polars as pl

ROOT=Path(__file__).resolve().parents[1]
SUB=ROOT/"submission_plosone"
manuscript=(SUB/"manuscript.tex").read_text(encoding="utf-8")
forms=(SUB/"PLOS_ONE_Submission_Form_Text.md").read_text(encoding="utf-8")
r=json.loads((ROOT/"outputs/review_round3/review_round3_analysis.json").read_text())
div={x["outcome"]:x for x in r["diversity"]}; th={x["rule"]:x for x in r["threshold_sensitivity"]}
checks={
"analysis_complete":r["status"]=="complete",
"flow_1000_to_169":r["sample_flow"]["initial_users"]==1000 and r["sample_flow"]["within_24_hours_and_same_tab"]==169,
"flow_feedback_counts":r["raw_window_audit"]["flow_counts"]["users_with_any_feedback_in_analysis_period"]==220,
"random_rows_removed":r["raw_window_audit"]["integrity"]["exact_duplicate_rows_removed"]==94225,
"standard_only_reanalysis_169":r["standard_only"]["focal"]["n"]==169,
"standard_only_negative":r["standard_only"]["focal"]["ci95_high"]<0,
"same_users_focal_nearest":r["control_selection_decomposition"]["common_user_ids"]==169,
"control_change_decomposed":r["control_selection_decomposition"]["changed_control"]==114,
"kernel_negative":r["continuous_weighted_estimator"]["ci95_high"]<0,
"nearest_adjusted_null":r["nearest_clock_covariate_adjusted"]["ci95_low"]<0<r["nearest_clock_covariate_adjusted"]["ci95_high"],
"thresholds_negative":all(th[x]["ci95_high"]<0 for x in ("threshold_0.0","threshold_0.5","threshold_0.7","threshold_0.9")),
"unknown_rule_negative":th["p50_low_confidence_as_unknown"]["n"]==169 and th["p50_low_confidence_as_unknown"]["ci95_high"]<0,
"fixed20_category_entropy_positive":div["fixed20valid_cat50_entropy"]["n"]==167 and div["fixed20valid_cat50_entropy"]["ci95_low"]>0,
"fixed20_category_richness_positive":div["fixed20valid_cat50_richness"]["ci95_low"]>0,
"fixed20_creator_richness_unclear":div["fixed20valid_author_richness"]["ci95_low"]<0<div["fixed20valid_author_richness"]["ci95_high"],
"rarefied_category_unclear":div["category_rarefied20"]["ci95_low"]<0<div["category_rarefied20"]["ci95_high"],
"candidate_distribution":r["candidate_control_distribution"]["median"]==12 and r["candidate_control_distribution"]["maximum"]==156,
"subsampling_four_seeds":len({x["seed"] for x in r["subsampling_monte_carlo_stability"]})==4,
"yi_yang_third_author_main":r"Yi Yang\textsuperscript{3}" in manuscript,
"no_separate_supplementary_file":not any(SUB.glob("supplementary*")),
"single_bib_file":sorted(x.name for x in SUB.glob("*.bib"))==["references.bib"],
"yongtao_deng_fifth_author":r"Yongtao Deng\textsuperscript{5*}" in manuscript,
"yongtao_deng_corresponding":"* d240201009@stu.cqupt.edu.cn" in manuscript,
"main_pdf_exists":(SUB/"manuscript.pdf").exists(),
"ranked_funding_ids":all(x in forms for x in ("25&ZD100","2026ZJYH-1-5","26Y030","26ZBGJ-B023","QD2024B01")),
}
report={"status":"pass" if all(checks.values()) else "fail","passed":sum(checks.values()),"total":len(checks),"checks":checks}
(ROOT/"outputs/review_round3/review_round3_verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
print(json.dumps(report,indent=2))
if not all(checks.values()): raise SystemExit(1)


