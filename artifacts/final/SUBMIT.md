# Final Submission Ranking & Selection Guide (Updated Dec 7)

All new candidate CSVs in `an2dl-dec4/subs/` were independently validated against `artifacts/next-phase/sample_submission.csv`: **14,736 rows**, exact `id,label` header and ID order, integer labels in `0–9`, zero missing values. No submissions were sent to Kaggle. See `artifacts/final/IDEAS.md` for the full feasibility audit and GPU launch decision (**0 GPU runs launched**, as no ≤ 8 GPU-hour run cleared the ≥ +0.003 expected-gain bar over `0.8787`).

## Ranked New CSVs Worth a Submission (Max 3)

1. **`an2dl-dec4/subs/mega_fullcrop_match.csv`** — **44-model full team mega-ensemble** (35% `r8` [20 full-frame, 0.8787] + 35% `r9` [14 crop, 0.8781] + 15% our 4-seed TTA16 EffV2M crop [0.8770] + 10% our 4-seed full-frame CNX-S S01/S23 + 5% our 2-seed balanced CNX-S crop), share-matched to exact **689** class-0 rows (`m = 0.913763`, fixing Mohab's `c0×1.5` double-boost bug that dropped `avg_crop_models_14_and_best` to `0.8775`).
   - *Honest OOF evidence:* Arithmetic mean tied or beat geometric, power, entropy-weighted, and temperature-scaled combination rules on both `E1+E2` (2,998 leak-free rows: `0.85168` vs geo `0.84989`, inv-entropy `0.85103`) and `D1-A` (1,199 rows). Exact 4.68% share-matching gained **`+0.00422`** over plain argmax on `E1+E2` (`0.85168 → 0.85590`), beat `m0 = 2.0` (`0.85452`), and avoided the **`−0.00377`** double-boost drop reproduced on already-boosted `E1+E2`.
2. **`an2dl-dec4/subs/r8_r9_match.csv`** — **Pure 34-model 50/50 blend of Mohab's `r8` (0.8787) + `r9` (0.8781)**, share-matched to exact **689** class-0 rows (`m = 0.946539`).
   - *Honest OOF evidence:* Same arithmetic-mean + share-matching validation above (`+0.00422` on 2,998 `E1+E2` rows), cleanly isolating the fix to `avg_crop_models_14_and_best` (`0.8775`, which over-boosted class 0 to ~768 rows / 5.21%) with minimal drift (**76** label diffs from `0.8787`, **56** from `r9`, **37** from `mega_fullcrop_match.csv`).
3. **`an2dl-dec4/subs/r8_r9_expwf1.csv`** — **Zero-parameter Bayes-optimal Expected-wF1 decoding** applied to properly **un-boosted** `0.5·(r8 / 2.0) + 0.5·(r9 / 1.5)` (raw unboosted c0 = 621; `r8 / 2.0` recovers `c0 = 598`, `meanP0 = 0.0472`, matching unboosted `r7`'s `599` / `0.0473`), landing at **661** class-0 rows (4.49%).
   - *Honest OOF evidence:* On `E1+E2` (2,998 leak-free rows, 5 grouped folds), zero-param `Expected-wF1(pi_orig)` beat plain argmax by **`+0.00530`** (**5/5 folds positive**, 95% bootstrap CI **`[+0.00007, +0.01033]`**, `P(>0) = 0.978`), beat `m0 = 2.0` by **`+0.00246`** (4/5 folds, `P(>0) = 0.946`), and edged out exact 4.68% share-matching by **`+0.00108`** (3/5 folds, 95% CI `[−0.00182, +0.00396]`, `P(>0) = 0.781`). Also positive on `E1` solo (`+0.00316`) and `D1-A` (`+0.00103`).

## Comparison Metrics (New Candidates)

| Rank | File | Models | Decoding / `m` | Final c0 (count / %) | Diff vs `0.8787` (`59401409`) | Diff vs `r9` (`0.8781`) | Diff vs `FINAL_div` (`0.8779`) | SHA-256 (prefix) |
|---:|---|---:|---|---:|---:|---:|---:|---|
| **1** | `an2dl-dec4/subs/mega_fullcrop_match.csv` | 44 | Share-match `m = 0.913763` | 689 (4.68%) | 94 | 60 | 83 | `5a26ce448656` |
| **2** | `an2dl-dec4/subs/r8_r9_match.csv` | 34 | Share-match `m = 0.946539` | 689 (4.68%) | 76 | 56 | 113 | `c86d3d21cd68` |
| **3** | `an2dl-dec4/subs/r8_r9_expwf1.csv` | 34 | Un-boost + `Exp-wF1(pi_orig)` | 661 (4.49%) | 79 | 92 | 131 | `ed50c7b39749` |

*Pairwise diffs among the 3 new CSVs:* `mega_fullcrop_match` vs `r8_r9_match` = **37**; `r8_r9_match` vs `r8_r9_expwf1` = **52**; `mega_fullcrop_match` vs `r8_r9_expwf1` = **68**.  
*Class counts of `mega_fullcrop_match.csv`:* `[689, 1569, 2279, 1722, 304, 1697, 1576, 2168, 1181, 1551]` — every single class within ±7 rows of the `0.8787` reference (`[689, 1575, 2275, 1724, 304, 1691, 1573, 2175, 1180, 1550]`).

## Should the Final 2-Pick Selection Change?

Current selection plan: `avg_all_class0_x2` (**0.8787**, full-frame) + `avg_crop_models_and_best` (**0.8782**, 60% early 6-crop + 40% best, `c0 ×1.5`).

**Recommendation — Yes, upgrade Pick 2 (after confirming on public LB):**
- **Keep Pick 1: `avg_all_class0_x2.csv` (`0.8787`, Kaggle `59401409`)** — Proven, scored full-frame multi-backbone anchor (20 models: ConvNeXt-S + EffV2M + ConvNeXt-DINOv3).
- **Upgrade Pick 2 to `an2dl-dec4/subs/mega_fullcrop_match.csv`** (assuming its public LB confirms in the `0.878+` cluster; otherwise use `r8_r9_match.csv`, or fall back to `avg_crop_models_and_best` at `0.8782` if both unexpectedly dip below `0.8778`):
  - `mega_fullcrop_match.csv` strictly subsumes `avg_crop_models_and_best` (44 models vs 26, incorporating all 14 of Mohab's crop models + our 4-seed TTA16 EffV2M crop + our full-frame/balanced CNX-S), eliminates the `c0×1.5` over-boost, and differs from `0.8787` on 94 rows — giving a cleaner, lower-variance, better-calibrated crop+full hedge for the private LB.
  - Note: Be realistic about expectations — none of these 3 CPU candidates is expected to jump by ≥ `+0.003` (expected gain is `+0.0005` to `+0.0015`, i.e., `~0.8785–0.8800`), because `r8` and `r9` already agree on 99.09% of test rows.

---

## Previous Phase Candidates (Retained for Reference)

| File | Class-0 `m` | Public LB | Diff vs `0.8787` | Status |
|---|---:|---:|---:|---|
| `an2dl-dec4/subs/FINAL_div.csv` | 0.795017 | **0.8779** | 146 | Superseded by `mega_fullcrop_match.csv` (adds `r9`) |
| `an2dl-dec4/subs/FINAL_div60.csv` | 0.716753 | — | 165 | Superseded by `mega_fullcrop_match.csv` |
| `an2dl-dec4/subs/effv2m_crop4_match.csv` | 0.697299 | — | 328 | Pooled into `mega_fullcrop_match.csv` |
| `an2dl-dec4/subs/cnxs_crop_balanced_match.csv` | 0.357630* | — | 285 | Triple-boosted standalone (`m < 0.5`); 5% weight in mega |
