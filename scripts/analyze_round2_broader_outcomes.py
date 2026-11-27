"""Estimate broader exploration outcomes for the calendar-constrained focal pairs."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]

def summarize(x, seed):
    x = x[np.isfinite(x)]; n = len(x); mean = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(n)); crit = float(stats.t.ppf(.975, n-1))
    rng = np.random.default_rng(seed); boot = np.empty(20000)
    for b in range(len(boot)): boot[b] = x[rng.integers(0, n, n)].mean()
    return {"n": n, "estimate": mean, "paired_t_ci_low": mean-crit*se,
            "paired_t_ci_high": mean+crit*se,
            "fixed_pair_bootstrap_ci_low": float(np.quantile(boot,.025)),
            "fixed_pair_bootstrap_ci_high": float(np.quantile(boot,.975))}

def main():
    pairs = pl.read_parquet(ROOT/"outputs/review_round2/round2_calendar_primary_pairs.parquet")
    old = pl.read_parquet(ROOT/"data/processed/kuairand_1k_candidate_controls_predcat_p50_h5.parquet")
    keys = pairs.select(["user_id","candidate_number"])
    joined = keys.join(old, on=["user_id","candidate_number"], how="left", validate="1:1")
    if joined.height != pairs.height or joined["pair_effect_same_tag_share"].null_count():
        raise RuntimeError("Focal-pair join failed")
    if not np.allclose(joined["pair_effect_same_tag_share"].to_numpy(),
                       pairs["pair_effect_delta_record_share"].to_numpy(), equal_nan=True):
        raise RuntimeError("Candidate numbering or focal outcome does not align")
    clean = joined.filter((pl.col("event_repeat_hate_next_5_batches") == 0) &
                          (pl.col("control_repeat_hate_next_5_batches") == 0))
    labels = {"pair_effect_tag_entropy":"Tag entropy",
              "pair_effect_unique_tags":"Unique tags",
              "pair_effect_unique_authors":"Unique authors",
              "pair_effect_author_hhi":"Author concentration (HHI)"}
    results=[]
    for i,(col,label) in enumerate(labels.items()):
        for j,(sample,frame) in enumerate((("all histories",joined),("no repeat feedback",clean))):
            row={"outcome":label,"sample":sample}; row.update(summarize(frame[col].to_numpy(),20260802+i*10+j)); results.append(row)
    out=ROOT/"outputs/review_round2/review_round2_broader_outcomes.json"
    out.write_text(json.dumps({"status":"complete","results":results},indent=2),encoding="utf-8")
    pl.DataFrame(results).write_csv(ROOT/"tables/table_review_round2_broader_outcomes.csv")
    print(json.dumps({"rows":len(results),"all_n":joined.height,"clean_n":clean.height},indent=2))

if __name__ == "__main__": main()
