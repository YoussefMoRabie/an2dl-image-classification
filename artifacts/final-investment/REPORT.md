# Final investment report

On 29 November, the validated H2_3f and BL9 CSVs were staged using H2 folds 0, 2, and 4. Neither Kaggle FULL commit reached training for either seed. Colab seed 2627 finished training but lost its runtime during inference. The user requested a fourth H2 member under these conditions, so the fixed H2 fold 1 commit was queued with 10.81 weekly GPU hours remaining.

BL8 gives half the weight to the five H1 folds and half to H2 folds 0 and 2. Its 14,736 IDs and labels passed validation. The H1 audit records best identity F1 and dihedral8 F1 at the selected checkpoint for each fold. No class offsets are used, and no leaderboard submissions are made.

The prior coordinator is stopped. V2-L has been dropped. The new notebook runs two seed processes on separate T4s. The training pools contain 4,328 true labels and 5,250 hard pseudo-labels at an effective confidence cutoff of 0.94933 under the 1.5 class cap. Each full-data seed must agree with H1 on at least 85% of test argmax labels to enter a blend.

## H1 checkpoint audit

| Fold | Best epoch | Best identity F1 | Dihedral8 F1 at checkpoint |
|---:|---:|---:|---:|
| 0 | 22 | 0.83323 | 0.83707 |
| 1 | 29 | 0.77569 | 0.78573 |
| 2 | 29 | 0.79608 | 0.80256 |
| 3 | 21 | 0.77589 | 0.77530 |
| 4 | 26 | 0.78846 | 0.79175 |

## Quota and queue

| Step | Weekly GPU hours used | Weekly GPU hours remaining | Status |
|---|---:|---:|---|
| Step 0 | 16.83 | 13.17 | BL8 and H1 five-fold audit validated on CPU. |
| Step 1 launch | 16.83 | 13.17 | [Private dual-T4 notebook](https://www.kaggle.com/code/youssefrabie22/an2dl-final-investment) v1 committed. |
| Queue steering | 16.83 | 13.17 | Old H2 fold 4 cancellation acknowledged. Keep the investment commit queued until 16:00 Rome time, then apply the one-retry rule. |
| 16:00 Rome | 16.83 | 13.17 | Still queued. Requested cancellation of the exact v1 session shown in the editor. |
| API replacement | 16.83 | 13.17 | Confirmed cancellation and committed [dual-T4 notebook](https://www.kaggle.com/code/youssefrabie22/an2dl-final-investment) v2 once. |
| an2dl-final-investment | 16.83 | 13.17 | Kaggle ended the notebook with CANCEL_ACKNOWLEDGED |
| 16:30 Rome | 16.83 | 13.17 | Commit status QUEUED. Prepared the 15 GB single-GPU fallback and TEAM_RUNS.md. Native P100 is retired on Kaggle. |
| Transfer preflight | — | — | Kaggle authenticated the proposed account as `youserabi3`. The user confirmed the account has dataset access and lacks access to the AN2DL competition itself. The transfer stopped at the competition-access requirement. |
| Training-only transfer review | — | — | Read the private AN2DL rules through the main account. The course prohibits code sharing between teams. Dataset access alone does not establish permission to transfer the competition notebook and teacher predictions to an account without competition access. Main-account v2 was queued at the latest check. |
| Secondary personal account review | — | — | The professor approved training on the secondary account for the course. Section 3 of Kaggle's active Terms of Use prohibits operating more than one active personal account. The notebook and teacher predictions were not transferred. |
| Colab fallback, 17:19 Rome | — | — | Switched to the official Colab CLI at the user's request. The Google authorization prompt is open and Keychain has no Colab CLI credential yet. The competition archive is downloading from Kaggle into private local staging. No data was transferred to Colab. Main-account Kaggle v2 remains queued. |
| Colab T4 allocated, 17:24 Rome | — | — | Google Colab CLI authenticated and allocated one Tesla T4 with 15.64 GB of GPU memory. Verified the archive CRC, image counts, and alignment of both teacher matrices to all 14,736 submission IDs locally. Automatic approval review blocked transfer of the private archive, teacher predictions, and training code until the user explicitly authorizes them for the private Colab runtime. Training has not started. |
| Colab launch, 17:33 Rome | 16.83 | 13.17 | The user approved the private Colab transfer. All 215 archive parts, the teacher bundle, and the worker source uploaded. Verified the teacher SHA-256 and the pinned ImageNet weights on Colab. Launched the single-T4 fallback for seed 2627. Its supervisor is running archive and data preflight. Kaggle v2 was still queued at launch. |
| Colab data audit | 16.83 | 13.17 | The reconstructed ZIP passed its SHA-256 check on Colab. The worker loaded all competition inputs and selected the intended 5,250 hard pseudo-labels at cutoff 0.94933. Colab uses the single-seed configuration. |
| Colab epoch 1 active | 16.83 | 13.17 | Confirmed seed 2627 loaded the pinned ConvNeXtV2-Base checkpoint and began optimizer steps on a Tesla T4. The first non-finite gradient window was skipped by the requested AMP guard. No scored submission was made. |
| Colab epoch 1 complete, 17:51 Rome | 16.83 | 13.17 | Training loss 1.08226, training accuracy 0.67634, 12m 51s, no non-finite loss steps and three skipped gradient windows. Colab showed one active runtime and a 0.00 compute-unit balance. At this pace the remaining epochs would finish around 22:20 Rome, before test inference. |
| Colab epoch 2 complete, 18:05 Rome | 16.83 | 13.17 | Passed the collapse check with loss 0.71014 and training accuracy 0.83807 in 12m 48s. No non-finite loss steps or skipped gradient windows this epoch. Continued seed 2627 at backbone LR 0.0001. |
| Step 1 | 16.89 | 13.11 | Dual-T4 run collected with confidence cutoff 0.94933. |
| Seed audit | 16.89 | 13.11 | Seed 2627 excluded after execution failure. |
| Seed audit | 16.89 | 13.11 | Seed 4817 excluded after execution failure. |
| Step 2 | 16.89 | 13.11 | Validated FINAL_B with 0 eligible full-data seeds. |
| Step 3 | 16.89 | 13.11 | [Fixed H2 fold 4](https://www.kaggle.com/code/youssefrabie22/an2dl-final-investment-fold4) v1 launched. |
| Seed audit | 19.18 | 10.82 | Seed 2627, actual seed 2627, agreement 0.8925; accepted. |
| Step 3 complete | 19.18 | 10.82 | Validated a separate FINAL_B_plus_f4 CSV. |
| Colab outcome, 29 Nov | 19.18 | 10.82 | Seed 2627 completed 22 epochs in 4h 40m of training. Final training accuracy was 0.98517 and loss was 0.32581. Colab lost its connection during inference and subsequently listed no active runtime. No prediction arrays could be recovered. |
| Kaggle v2 failure diagnosis, 29 Nov | 19.18 | 10.82 | The seed workers raced to install the pinned `timm` package in the shared runtime, and neither reached training. The validated v2 FINAL_B is byte-identical to BL8. Fixed H2 fold 4 separately completed 22 epochs with dihedral8 weighted F1 0.80591 and H1 test agreement 0.89251. |
| Kaggle v3 queued, 02:25 Rome | 19.18 | 10.82 | [Private dual-T4 notebook](https://www.kaggle.com/code/youssefrabie22/an2dl-final-investment) v3 committed with `timm` installed and verified by the parent before starting either worker. All seven teacher inputs and privacy settings were checked. Monitoring and version-specific output collection are active. |
| H2_3f and BL9 export | 19.19 | 10.81 | Verified folds 0, 2, and 4 and all 14,736 test IDs. H2_3f gives one-third weight to each fold. BL9 gives half the weight to H1's five-fold mean and half to H2_3f. Both CSVs passed validation with zero offsets. |
| Kaggle v3 diagnosis | 19.19 | 10.81 | The live log ended in a missing `TIMM_VERSION` error before either seed started. Defined and checked the pinned version in the parent before its bootstrap. FINAL_A remains unavailable and the existing FINAL_B is the v2 BL8 copy. |
| H2 fold 1 launched | 19.19 | 10.81 | [Private fixed-recipe H2 fold 1](https://www.kaggle.com/code/youssefrabie22/an2dl-final-investment-fold1) v1 committed and confirmed QUEUED. Fold 1 uses the verified grouped split and the same training recipe as fixed fold 4. Collection and validation are active. |
| an2dl-final-investment | 19.19 | 10.81 | Kaggle ended the notebook with ERROR |
| Seed audit | 23.14 | 6.86 | Seed 2627, actual seed 2627, agreement 0.9021; accepted. |
| H2 fold 1 audit | 23.14 | 6.86 | Accepted. Dihedral8 weighted F1 0.78881. |
