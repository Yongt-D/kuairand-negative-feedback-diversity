"""Analyses requested in the third major-revision review."""
from __future__ import annotations

import json, math
from pathlib import Path
import numpy as np
import polars as pl
from scipy import stats

import analyze_review_round2 as r2
from audit_kuairand_1k_resubmission import load_logs
from build_kuairand_1k_primary_pairs import load_video_arrays

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "review_round3"
TABLES = ROOT / "tables"
PAIR_FILE = ROOT / "outputs/review_round2/round2_calendar_primary_pairs.parquet"
CAND_FILE = ROOT / "data/processed/kuairand_1k_round2_candidates_p50.parquet"
PRED_FILE = ROOT / "data/processed/kuairand_1k_predicted_categories.parquet"

def ci(x, seed=20260803, reps=20000):
    x=np.asarray(x,float); x=x[np.isfinite(x)]; rng=np.random.default_rng(seed)
    draws=np.empty(reps)
    for s in range(0,reps,500):
        q=min(500,reps-s); draws[s:s+q]=x[rng.integers(0,len(x),(q,len(x)))].mean(1)
    return {"n":len(x),"estimate":float(x.mean()),"ci95_low":float(np.quantile(draws,.025)),"ci95_high":float(np.quantile(draws,.975))}

def entropy(x):
    x=x[x>=0]
    if not len(x): return np.nan
    c=np.unique(x,return_counts=True)[1].astype(float); p=c/c.sum(); return float(-(p*np.log(p)).sum())

def hhi(x):
    x=x[x>=0]
    if not len(x): return np.nan
    c=np.unique(x,return_counts=True)[1].astype(float); p=c/c.sum(); return float((p*p).sum())

def rare_richness(x,k=20):
    x=x[x>=0]; n=len(x)
    if n<k: return np.nan
    counts=np.unique(x,return_counts=True)[1]
    den=math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)
    total=0.0
    for count in counts:
        if n-count<k: p0=0.0
        else: p0=math.exp(math.lgamma(n-count+1)-math.lgamma(k+1)-math.lgamma(n-count-k+1)-den)
        total += 1-p0
    return total

def pooled(starts,stops,b,arr,side):
    return arr[int(starts[b-5] if side=="pre" else stops[b]):int(starts[b] if side=="pre" else stops[b+5])]

def did_metric(e_pre,e_post,c_pre,c_post,fn): return (fn(e_post)-fn(e_pre))-(fn(c_post)-fn(c_pre))

def load_video_measurements(max_video):
    pred=pl.read_parquet(PRED_FILE).select("video_id","category_id","category_prob")
    ids=pred["video_id"].to_numpy(); cat=np.full(max_video+1,-1,np.int32); prob=np.zeros(max_video+1,np.float32)
    ok=ids<=max_video; cat[ids[ok]]=pred["category_id"].to_numpy()[ok]; prob[ids[ok]]=pred["category_prob"].to_numpy()[ok]
    authors,_=load_video_arrays(.5)
    if len(authors)<max_video+1: authors=np.pad(authors,(0,max_video+1-len(authors)),constant_values=-1)
    return cat,prob,authors

def raw_window_analyses(pairs):
    logs,integrity=load_logs(); users=logs["user_id"].to_numpy(); videos=logs["video_id"].to_numpy(); times=logs["time_ms"].to_numpy(); dates=logs["date"].to_numpy()
    hate=logs["is_hate"].to_numpy().astype(np.int8); rand=logs["is_rand"].to_numpy().astype(np.int8); flow_flags=[]
    cat,prob,authors=load_video_measurements(int(videos.max())); cats=cat[videos]; probs=prob[videos]; auth=authors[videos]
    cats50=np.where((cats>=0)&(probs>=.5),cats,-1)
    pair_map={int(x["user_id"]):x for x in pairs.to_dicts()}; bounds=np.r_[0,np.flatnonzero(users[1:]!=users[:-1])+1,len(users)]
    metric_rows=[]; threshold_rows=[]; provenance=[]; confidence=[]
    retained=set(pair_map); activity=[]
    for left,right in zip(bounds[:-1],bounds[1:]):
        uid=int(users[left]); lt=times[left:right]; starts=np.r_[0,np.flatnonzero(lt[1:]!=lt[:-1])+1]; stops=np.r_[starts[1:],right-left]
        activity.append({"user_id":uid,"retained":int(uid in retained),"records":right-left,"batches":len(starts),"negative_feedback":int(hate[left:right].sum()),"random_share":float(rand[left:right].mean())})
        bh=np.add.reduceat(hate[left:right],starts); bd=dates[left+starts]; any_hate=bool(np.any((bd>=20220422)&(bh>0))); any_single=bool(np.any((bd>=20220422)&(bh==1))); isolated=False
        prefix=np.r_[0,np.cumsum(bh>0,dtype=np.int64)]
        for b0 in np.flatnonzero((bd>=20220422)&(bh==1)):
            if b0>=20 and prefix[b0]-prefix[b0-20]==0: isolated=True; break
        flow_flags.append({"user_id":uid,"any_feedback":int(any_hate),"single_feedback_batch":int(any_single),"isolated_single_feedback":int(isolated)})
        if uid not in pair_map: continue
        row=pair_map[uid]; et=int(row["event_time_ms"]); ct=int(row["control_time_ms"])
        eb=int(np.flatnonzero(lt[starts]==et)[0]); cb=int(np.flatnonzero(lt[starts]==ct)[0])
        windows={}
        for kind,b in (("event",eb),("control",cb)):
            for side in ("pre","post"):
                sl=slice(int(starts[b-5] if side=="pre" else stops[b]),int(starts[b] if side=="pre" else stops[b+5]))
                windows[(kind,side)]={"cat":cats[left:right][sl],"cat50":cats50[left:right][sl],"prob":probs[left:right][sl],"author":auth[left:right][sl],"rand":rand[left:right][sl]}
                confidence.extend(windows[(kind,side)]["prob"].tolist())
        # Randomized-record provenance.
        ei=slice(int(starts[eb]),int(stops[eb])); ci_=slice(int(starts[cb]),int(stops[cb]))
        eidx_rand=rand[left:right][ei]; cidx_rand=rand[left:right][ci_]
        provenance.append({"user_id":uid,"event_signal_is_random":int(row["event_is_rand"]),
            "event_index_random_records":int(eidx_rand.sum()),"control_index_random_records":int(cidx_rand.sum()),
            "event_index_records":len(eidx_rand),"control_index_records":len(cidx_rand),
            "event_index_mixed_stream":int(eidx_rand.min()!=eidx_rand.max()),"control_index_mixed_stream":int(cidx_rand.min()!=cidx_rand.max()),
            **{f"{k}_{s}_random_records":int(windows[(k,s)]["rand"].sum()) for k in ("event","control") for s in ("pre","post")},
            **{f"{k}_{s}_records":len(windows[(k,s)]["rand"]) for k in ("event","control") for s in ("pre","post")}})
        # Exposure-standardized diversity metrics.
        m={"user_id":uid}
        for source,label,fn in (("cat50","category_entropy",entropy),("cat50","category_richness",lambda x:float(len(np.unique(x[x>=0])))),
                                ("author","creator_richness",lambda x:float(len(np.unique(x[x>=0])))),("author","creator_hhi",hhi),
                                ("cat50","category_rarefied20",lambda x:rare_richness(x,20)),("author","creator_rarefied20",lambda x:rare_richness(x,20))):
            arrs={key:windows[key][source] for key in windows}; m[label]=did_metric(arrs[("event","pre")],arrs[("event","post")],arrs[("control","pre")],arrs[("control","post")],fn)
        # Exactly 20 valid records on each side for entropy/richness/HHI.
        for source in ("cat50","author"):
            fixed={}; fixed_pos={}
            for kind,b in (("event",eb),("control",cb)):
                base=cats50[left:right] if source=="cat50" else auth[left:right]
                pos=np.flatnonzero(base>=0); pre_pos=pos[pos<int(starts[b])][-20:]; post_pos=pos[pos>=int(stops[b])][:20]
                fixed[(kind,"pre")]=base[pre_pos] if len(pre_pos)==20 else np.array([],int)
                fixed[(kind,"post")]=base[post_pos] if len(post_pos)==20 else np.array([],int)
                fixed_pos[(kind,"pre")]=pre_pos; fixed_pos[(kind,"post")]=post_pos
            disjoint=(len(fixed_pos[("control","post")])==20 and len(fixed_pos[("event","pre")])==20 and fixed_pos[("control","post")][-1] < fixed_pos[("event","pre")][0])
            for label,fn in (("entropy",entropy),("richness",lambda x:float(len(np.unique(x))) if len(x) else np.nan),("hhi",hhi)):
                m[f"fixed20valid_{source}_{label}"]=did_metric(fixed[("event","pre")],fixed[("event","post")],fixed[("control","pre")],fixed[("control","post")],fn) if disjoint else np.nan
            m[f"fixed20valid_{source}_windows_disjoint"]=int(disjoint)
        for kind in ("event","control"):
            for side in ("pre","post"):
                w=windows[(kind,side)]; m[f"{kind}_{side}_records"]=len(w["cat"]); m[f"{kind}_{side}_valid_category_records"]=int((w["cat50"]>=0).sum()); m[f"{kind}_{side}_valid_creator_records"]=int((w["author"]>=0).sum())
        metric_rows.append(m)
        # Threshold and unknown-category sensitivity on the identical matched pairs.
        event_record_index=left+int(starts[eb])+int(np.flatnonzero(hate[left+starts[eb]:left+stops[eb]]==1)[0]); target=int(cat[videos[event_record_index]])
        for th in (0.0,.5,.7,.9):
            if target<0 or prob[videos[event_record_index]]<th: continue
            shares={}
            cover={}
            for key,w in windows.items():
                valid=(w["cat"]>=0)&(w["prob"]>=th); shares[key]=float((w["cat"][valid]==target).mean()) if valid.any() else np.nan; cover[key]=float(valid.mean())
            threshold_rows.append({"user_id":uid,"rule":f"threshold_{th:.1f}","effect":(shares[("event","post")]-shares[("event","pre")])-(shares[("control","post")]-shares[("control","pre")]),**{f"{k}_{s}_coverage":cover[(k,s)] for k in ("event","control") for s in ("pre","post")}})
        shares={}
        for key,w in windows.items(): shares[key]=float((w["cat"]==target).mean()) # low-confidence/missing values form the unknown category.
        threshold_rows.append({"user_id":uid,"rule":"p50_low_confidence_as_unknown","effect":(shares[("event","post")]-shares[("event","pre")])-(shares[("control","post")]-shares[("control","pre")]),**{f"{k}_{s}_coverage":1.0 for k in ("event","control") for s in ("pre","post")}})
    metrics=pl.DataFrame(metric_rows); thresholds=pl.DataFrame(threshold_rows); prov=pl.DataFrame(provenance); act=pl.DataFrame(activity); flow=pl.DataFrame(flow_flags)
    flow_counts={"users_with_any_feedback_in_analysis_period":int(flow["any_feedback"].sum()),"users_with_single_feedback_batch":int(flow["single_feedback_batch"].sum()),"users_with_isolated_single_feedback_after_20_batch_washout":int(flow["isolated_single_feedback"].sum())}
    metric_summary=[]
    for col in metrics.columns:
        if col=="user_id" or col.endswith("records") or col.endswith("windows_disjoint"): continue
        metric_summary.append({"outcome":col,**ci(metrics[col].to_numpy(),20260820+len(metric_summary),10000)})
    threshold_summary=[]
    for group in thresholds.partition_by("rule"):
        item={"rule":group["rule"][0],**ci(group["effect"].to_numpy(),20260900+len(threshold_summary),10000)}
        for k in ("event","control"):
            for s in ("pre","post"): item[f"{k}_{s}_coverage"]=float(group[f"{k}_{s}_coverage"].mean())
        threshold_summary.append(item)
    # Major rejected-category heterogeneity, IDs only because labels are predictions.
    hetero=[]
    joined=pairs.select("user_id","target_tag","pair_effect_delta_record_share")
    for g in joined.partition_by("target_tag"):
        if g.height>=8: hetero.append({"target_category_id":int(g["target_tag"][0]),**ci(g["pair_effect_delta_record_share"].to_numpy(),20261000+len(hetero),5000)})
    def group_activity(flag):
        g=act.filter(pl.col("retained")==flag); return {"users":g.height,"records_median":float(g["records"].median()),"batches_median":float(g["batches"].median()),"negative_feedback_median":float(g["negative_feedback"].median()),"random_share_mean":float(g["random_share"].mean())}
    raw_report={"integrity":integrity,"flow_counts":flow_counts,"randomized_provenance":{"focal_pairs":prov.height,"event_signals_random":int(prov["event_signal_is_random"].sum()),"event_index_random_records":int(prov["event_index_random_records"].sum()),"control_index_random_records":int(prov["control_index_random_records"].sum()),"event_index_mixed_batches":int(prov["event_index_mixed_stream"].sum()),"control_index_mixed_batches":int(prov["control_index_mixed_stream"].sum())}}
    for k in ("event","control"):
        for s in ("pre","post"):
            raw_report["randomized_provenance"][f"{k}_{s}_random_records"]=int(prov[f"{k}_{s}_random_records"].sum()); raw_report["randomized_provenance"][f"{k}_{s}_records"]=int(prov[f"{k}_{s}_records"].sum())
    raw_report["confidence_distribution"]={"n":len(confidence),"mean":float(np.mean(confidence)),"q01":float(np.quantile(confidence,.01)),"q05":float(np.quantile(confidence,.05)),"q25":float(np.quantile(confidence,.25)),"median":float(np.median(confidence)),"q75":float(np.quantile(confidence,.75)),"q95":float(np.quantile(confidence,.95))}
    raw_report["activity_comparison"]={"retained":group_activity(1),"not_retained":group_activity(0)}
    metrics.write_csv(TABLES/"table_review_round3_exposure_standardized_diversity_user.csv"); thresholds.write_csv(TABLES/"table_review_round3_threshold_user.csv"); prov.write_csv(TABLES/"table_review_round3_random_provenance_user.csv")
    pl.DataFrame(metric_summary).write_csv(TABLES/"table_review_round3_exposure_standardized_diversity.csv"); pl.DataFrame(threshold_summary).write_csv(TABLES/"table_review_round3_threshold_sensitivity.csv"); pl.DataFrame(hetero).write_csv(TABLES/"table_review_round3_category_heterogeneity.csv")
    return raw_report,metric_summary,threshold_summary,hetero

def specification_extensions(frame):
    specs={s["name"]:s for s in r2.SPECS}; names=["caliper_2h","caliper_6h","caliper_12h","caliper_24h","caliper_72h","caliper_24h_exact_tab_index_balanced","nearest_clock_24h_exact_tab"]
    selected={}; prepared={}
    for name in names:
        prepared[name]=r2.prepare(frame,specs[name]); selected[name]=r2.selected_frame(frame,prepared[name])
    common=set(selected[names[0]]["user_id"].to_list())
    for name in names[1:]: common &= set(selected[name]["user_id"].to_list())
    rows=[]
    for name in names:
        allrep=r2.describe_spec(selected[name],specs[name]); com=selected[name].filter(pl.col("user_id").is_in(list(common)))
        elig=frame.filter((pl.col("time_gap_hours")<=float(specs[name].get("caliper",24))) & ((pl.col("event_tab")==pl.col("control_tab")) if specs[name].get("exact_tab") else pl.lit(True)))
        counts=elig.group_by("user_id").len()["len"].to_numpy()
        rows.append({"specification":name,"all_users":selected[name].height,"all_estimate":float(selected[name][r2.OUTCOMES["record_weighted"]].mean()),"common_users":len(common),"common_estimate":float(com[r2.OUTCOMES["record_weighted"]].mean()),"median_gap_hours":allrep["time_gap_hours"]["median"],"max_pre_smd":allrep["maximum_pre_absolute_smd"],"max_index_smd":allrep["maximum_index_absolute_smd"],"candidate_count_median":float(np.median(counts)),"candidate_count_q25":float(np.quantile(counts,.25)),"candidate_count_q75":float(np.quantile(counts,.75))})
    focal=selected["caliper_24h_exact_tab_index_balanced"]; nearest=selected["nearest_clock_24h_exact_tab"]
    f=focal.select("user_id","row_id",r2.OUTCOMES["record_weighted"]).rename({"row_id":"focal_row",r2.OUTCOMES["record_weighted"]:"focal_effect"}); n=nearest.select("user_id","row_id",r2.OUTCOMES["record_weighted"]).rename({"row_id":"nearest_row",r2.OUTCOMES["record_weighted"]:"nearest_effect"}); comp=f.join(n,on="user_id")
    changed=comp.filter(pl.col("focal_row")!=pl.col("nearest_row"))
    decomposition={"users_focal":focal.height,"users_nearest":nearest.height,"common_user_ids":comp.height,"same_selected_control":int((comp["focal_row"]==comp["nearest_row"]).sum()),"changed_control":changed.height,"focal_estimate":float(comp["focal_effect"].mean()),"nearest_estimate":float(comp["nearest_effect"].mean()),"mean_difference_among_changed_controls":float((changed["focal_effect"]-changed["nearest_effect"]).mean())}
    # Continuous temporal-covariate kernel on the 24-hour same-tab candidate set.
    elig=frame.filter((pl.col("time_gap_hours")<=24)&(pl.col("event_tab")==pl.col("control_tab")))
    p=prepared["caliper_24h_exact_tab_index_balanced"]; scale=p.scale(); features=p.features; weights=p.weights
    kernel=[]
    for g in elig.partition_by("user_id"):
        ev=np.asarray(g.select([f"event_{x}" for x in features]).row(0),float); co=g.select([f"control_{x}" for x in features]).to_numpy().astype(float); d=np.sqrt(np.sum((((co-ev)/scale)*weights)**2,axis=1)); gap=g["time_gap_hours"].to_numpy(); w=np.exp(-d-gap/12); w=w/w.sum(); effect=g[r2.OUTCOMES["record_weighted"]].to_numpy(); rec={"user_id":int(g["user_id"][0]),"effect":float(w@effect),"weighted_gap":float(w@gap)}
        for j,x in enumerate(features): rec[f"event_{x}"]=ev[j]; rec[f"control_{x}"]=float(w@co[:,j])
        kernel.append(rec)
    kernel=pl.DataFrame(kernel); kernel_balance={x:abs(r2.smd(kernel[f"event_{x}"].to_numpy(),kernel[f"control_{x}"].to_numpy())) for x in features}
    kernel_report={**ci(kernel["effect"].to_numpy(),20261101,20000),"formula":"within-user weights proportional to exp(-weighted standardized covariate distance - calendar_gap_hours/12)","weighted_gap_mean":float(kernel["weighted_gap"].mean()),"max_smd":max(kernel_balance.values())}
    # HC3 covariate adjustment of the nearest-clock paired effects.
    adj_features=r2.BASE_FEATURES+r2.INDEX_FEATURES; X=np.column_stack([nearest[f"event_{x}"].to_numpy()-nearest[f"control_{x}"].to_numpy() for x in adj_features]); X=X/np.where(X.std(0,ddof=1)>1e-8,X.std(0,ddof=1),1); X=np.column_stack([np.ones(len(X)),X]); y=nearest[r2.OUTCOMES["record_weighted"]].to_numpy(); inv=np.linalg.pinv(X.T@X); beta=inv@X.T@y; resid=y-X@beta; h=np.sum((X@inv)*X,axis=1); u=resid/np.maximum(1-h,1e-6); cov=inv@(X.T@(X*(u*u)[:,None]))@inv; se=float(np.sqrt(cov[0,0])); nearest_adjusted={"n":len(y),"estimate_at_zero_covariate_difference":float(beta[0]),"hc3_se":se,"ci95_low":float(beta[0]-1.96*se),"ci95_high":float(beta[0]+1.96*se),"covariates":adj_features,"definition":"OLS prediction at zero event-control covariate difference with HC3 interval"}
    # Monte Carlo stability across four 5000-draw seeds.
    stability=[]
    for seed in (20260803,20260813,20260823,20260833):
        res=r2.subsampling_inference(frame,prepared["caliper_24h_exact_tab_index_balanced"],focal,5000,seed)
        for power,v in res.items(): stability.append({"seed":seed,"power":power,"m":v["subsample_m"],"ci95_low":v["ci95_low"],"ci95_high":v["ci95_high"]})
    pl.DataFrame(rows).write_csv(TABLES/"table_review_round3_common_sample_specs.csv"); pl.DataFrame(stability).write_csv(TABLES/"table_review_round3_subsampling_stability.csv")
    return rows,decomposition,kernel_report,nearest_adjusted,stability

def main():
    OUT.mkdir(parents=True,exist_ok=True); TABLES.mkdir(parents=True,exist_ok=True)
    pairs=pl.read_parquet(PAIR_FILE); frame=pl.read_parquet(CAND_FILE).with_row_index("row_id")
    eligible=frame.filter((pl.col("time_gap_hours")<=24)&(pl.col("event_tab")==pl.col("control_tab"))).group_by("user_id").len()["len"].to_numpy()
    candidate_distribution={"users":len(eligible),"minimum":int(eligible.min()),"q25":float(np.quantile(eligible,.25)),"median":float(np.median(eligible)),"q75":float(np.quantile(eligible,.75)),"q90":float(np.quantile(eligible,.9)),"maximum":int(eligible.max())}
    raw,diversity,thresholds,hetero=raw_window_analyses(pairs)
    specs,decomp,kernel,nearest_adj,stability=specification_extensions(frame)
    standard=json.loads((OUT/"standard_only/analysis/review_round2_analysis.json").read_text(encoding="utf-8"))
    report={"status":"complete","focal_pairs":pairs.height,"candidate_control_distribution":candidate_distribution,"sample_flow":{"initial_users":1000,"excluded_no_eligible_isolated_event":787,"eligible_first_isolated_event":213,"excluded_insufficient_future_batches":1,"excluded_invalid_index_category":2,"excluded_no_historical_target_category_control":1,"eligible_any_historical_control":209,"within_24_hours":184,"within_24_hours_and_same_tab":169},"raw_window_audit":raw,"diversity":diversity,"threshold_sensitivity":thresholds,"category_heterogeneity":hetero,"common_sample_specifications":specs,"control_selection_decomposition":decomp,"continuous_weighted_estimator":kernel,"nearest_clock_covariate_adjusted":nearest_adj,"subsampling_monte_carlo_stability":stability,"standard_only":{"candidate_rows":standard["specifications"][0]["users"],"focal":standard["calendar_primary_outcomes"]["record_weighted"],"subsampling":standard["calendar_primary_subsampling_inference"]}}
    (OUT/"review_round3_analysis.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({"candidate_control_distribution":candidate_distribution,"randomized":raw["randomized_provenance"],"standard_only_focal":report["standard_only"]["focal"],"decomposition":decomp,"kernel":kernel,"nearest_adjusted":nearest_adj},indent=2))

if __name__=="__main__": main()
