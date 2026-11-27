# From User Signals to Subsequent Content Supply: Explicit Negative Feedback and Exposure Diversity in Short-Video Recommendation

This repository contains all author-generated analysis, verification, and figure-generation code, along with the compact derived numerical datasets underlying every table and figure reported in the *PLOS ONE* manuscript:

> **Zi Q, Liu H, Yang Y, Jiang P, Deng Y.** *From user signals to subsequent content supply: Explicit negative feedback and exposure diversity in short-video recommendation.* *PLOS ONE* (2026).

**Public repository URL:** `https://github.com/Yongt-D/kuairand-negative-feedback-diversity`  
**License:** MIT License for author-generated code (see `LICENSE`). Third-party KuaiRand-1K source data remain governed by their original CC BY-SA 4.0 license.

---

## 1. Public Source Datasets (Not Redistributed Here)

All raw data analyzed in this study are third-party, publicly released, de-identified datasets archived without access restrictions:

1. **KuaiRand-1K Interaction Logs and Item Metadata** (Gao et al., CIKM 2022, https://doi.org/10.1145/3511808.3557624):
   - Project portal: https://kuairand.com/
   - Official GitHub repository: https://github.com/chongminggao/KuaiRand
   - Persistent Zenodo archive: https://doi.org/10.5281/zenodo.10439422
   - Exact files used:
     - `log_standard_4_08_to_4_21_1k.csv`
     - `log_standard_4_22_to_5_08_1k.csv`
     - `log_random_4_22_to_5_08_1k.csv`
     - `video_features_basic_1k.csv`

2. **KuaiRand Model-Predicted Video Categories** (Gao, 2026):
   - Persistent Zenodo archive: https://doi.org/10.5281/zenodo.18159199
   - Exact file used: `kuairand_video_categories.csv`

Place the downloaded raw files under:

```text
data/raw/KuaiRand-1K/KuaiRand-1K/data/
    log_standard_4_08_to_4_21_1k.csv
    log_standard_4_22_to_5_08_1k.csv
    log_random_4_22_to_5_08_1k.csv
    video_features_basic_1k.csv
data/raw/kuairand_video_categories.csv
```

---

## 2. Repository Structure

```text
.
├── README.md                              # This documentation
├── LICENSE                                # MIT license (code) + third-party data notice
├── CITATION.cff                           # Machine-readable software citation metadata
├── requirements.txt                       # Verified Python 3.10 dependencies
├── SHA256SUMS.txt                         # Cryptographic checksums for integrity verification
├── scripts/
│   ├── audit_kuairand_1k_resubmission.py        # Raw-log sequence & duplicate audit
│   ├── extract_kuairand_1k_categories.py        # Predicted category extraction & coverage audit
│   ├── build_kuairand_1k_primary_pairs.py       # Batch construction & baseline candidate pairs
│   ├── build_round2_enhanced_candidates.py      # Calendar-constrained matching candidates
│   ├── analyze_review_round2.py                 # Matching specifications, balance, diagnostics
│   ├── analyze_review_round2_extensions.py      # Paired t, m-out-of-n subsampling, weighting
│   ├── analyze_round2_broader_outcomes.py       # Five-batch category & creator exploration metrics
│   ├── run_round3_standard_only.py              # Complete standard-only (is_rand=0) reanalysis
│   ├── analyze_review_round3.py                 # Thresholds, rarefaction, fixed-20, stability checks
│   ├── verify_review_round2.py                  # Automated consistency checks (matching/inference)
│   ├── verify_review_round3.py                  # Automated consistency checks (sensitivity/diversity)
│   ├── verify_public_results.py                 # Standalone public-repository statistical & artifact check
│   ├── make_review_round2_artifacts.py          # Original round-2 summary table & plot generator
│   ├── make_review_round3_design_figure.py      # TikZ compiler for schematic diagrams
│   └── build_publication_figures.py             # Generates revised PLOS ONE Fig1-Fig4 (PDF & 300-dpi TIFF)
├── figures/
│   └── tikz/
│       ├── figure1_design_overview_tikz.tex     # Editable TikZ source for Fig 1
│       └── figure3_diversity_profile_tikz.tex   # Editable TikZ source for Fig 3
├── tables/                                # Compact derived CSVs underlying all tables & figures
└── outputs/                               # Compact JSON summaries and verification logs
```

---

## 3. Environment Setup

Verified environment: **Python 3.10.20** (TeX Live 2024 `pdflatex` required only to recompile TikZ figures `Fig1` and `Fig3`).

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 4. Fast Verification & Figure Reproduction (No Raw Logs Required)

All compact derived numerical results underlying Tables 1–9 and Figures 1–4 are included in `tables/` and `outputs/`. To regenerate publication-grade `Fig1`–`Fig4` (both vector PDFs and 300-dpi LZW TIFFs) directly from the derived outputs:

```bash
python -B scripts/build_publication_figures.py
```

To verify internal numerical consistency of all stored analysis outputs and regenerated figures:

```bash
python -B scripts/verify_public_results.py
```

---

## 5. Full End-to-End Reproduction From Raw KuaiRand-1K Logs

After downloading the KuaiRand-1K files and `kuairand_video_categories.csv` into `data/raw/` (see Section 1), run the pipeline from the repository root in the following order:

```bash
# Step 1: Audit raw sequences and extract predicted video categories
python -B scripts/audit_kuairand_1k_resubmission.py
python -B scripts/extract_kuairand_1k_categories.py

# Step 2: Construct candidate historical controls and run focal matching & extensions
python -B scripts/build_kuairand_1k_primary_pairs.py --category-threshold 0.5
python -B scripts/build_round2_enhanced_candidates.py
python -B scripts/analyze_review_round2.py
python -B scripts/analyze_review_round2_extensions.py
python -B scripts/analyze_round2_broader_outcomes.py

# Step 3: Remove all randomized exposures (is_rand=1) and run sensitivity & stability suite
python -B scripts/run_round3_standard_only.py
python -B scripts/analyze_review_round3.py

# Step 4: Regenerate tables, publication figures (PDF & 300-dpi TIFF), and run verification
python -B scripts/make_review_round2_artifacts.py
python -B scripts/build_publication_figures.py
python -B scripts/verify_review_round2.py
python -B scripts/verify_review_round3.py
```

*(Note: `round2` and `round3` in script filenames are internal development stage names corresponding to the primary matching/inference analysis and the standard-only/sensitivity/diversity analysis reported in the final manuscript.)*

---

## 6. Mapping of Derived Files to Manuscript Tables and Figures

| Manuscript Item | Underlying Derived Data / Source Script |
| --- | --- |
| **Table 1** (Focal sample construction) | `outputs/review_round3/review_round3_analysis.json` (`sample_flow`, `raw_window_audit.flow_counts`) |
| **Table 2** (Randomized-record provenance) | `outputs/review_round3/review_round3_analysis.json` (`raw_window_audit.randomized_provenance`); `tables/table_review_round3_random_provenance_user.csv` |
| **Table 3** (Primary estimate & design sensitivity) | `tables/table_review_round2_inference.csv`; `outputs/review_round3/review_round3_analysis.json` |
| **Table 4** (Subsampling Monte Carlo stability) | `tables/table_review_round3_subsampling_stability.csv` |
| **Table 5** (All-sample & 83-user common-sample specs) | `tables/table_review_round3_common_sample_specs.csv` |
| **Table 6** (Category-confidence sensitivity) | `tables/table_review_round3_threshold_sensitivity.csv`; `tables/table_review_round3_threshold_user.csv` |
| **Table 7** (Category heterogeneity, $n \ge 8$) | `tables/table_review_round3_category_heterogeneity.csv` |
| **Table 8 & Table 9** (Exposure-standardized diversity & record counts) | `tables/table_review_round3_exposure_standardized_diversity.csv`; `tables/table_review_round3_exposure_standardized_diversity_user.csv`; `tables/table_review_round2_broader_outcomes.csv` |
| **Fig 1** (Design overview & sample funnel) | `figures/tikz/figure1_design_overview_tikz.tex`; `scripts/build_publication_figures.py` |
| **Fig 2** (Calendar & matching specifications) | `tables/table_review_round2_key_specs.csv`; `scripts/build_publication_figures.py` |
| **Fig 3** (Exposure-standardized diversity profile) | `outputs/review_round3/review_round3_analysis.json`; `figures/tikz/figure3_diversity_profile_tikz.tex`; `scripts/build_publication_figures.py` |
| **Fig 4** (Batch trajectory & outcome definitions) | `tables/table_review_round2_event_time.csv`; `tables/table_review_round2_outcomes.csv`; `scripts/build_publication_figures.py` |
