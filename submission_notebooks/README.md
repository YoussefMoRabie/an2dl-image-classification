# AN2DL 2026/27 challenge - Ministry of Overfitting

Code for our report (`final_report.pdf`). The final submission scores 0.8858 public weighted F1
(`final_nor89_8d_g4.csv`), and the second selection 0.8852 (`final_per_run.csv`).

All notebooks are executed and show their outputs. The Kaggle training runs read the competition
images plus two of our Kaggle datasets: `an2dl-meta` (cleaned `train_list.csv`, pseudo label files)
and the competition data. Only general-purpose pretrained weights from `timm` are used.

| # | notebook | report | what it shows |
|---|---|---|---|
| 01 | `01_data_cleaning.ipynb` | Sec. 2 | finds the 333 alien images, matches the 997 bright copies and undoes their swapped labels, builds the 5-fold grouped split (`train_list.csv`) |
| 02 | `02_frozen_svm_baseline.ipynb` | E01 | frozen DINOv2-S + ResNet-18 features with an RBF SVM |
| 03 | `03_convnext_supervised_baseline.ipynb` | E02 | ConvNeXt-Small 5-fold on the cleaned data, our training script `train.py` |
| 04 | `04_swin_pseudo_labels.ipynb` | E03 | Swin-Small 5-fold with round 2 pseudo labels (same script) |
| 05 | `05_pseudo_labels_and_cnn_blends.ipynb` | E03-E05 | rebuilds all pseudo label rounds, class-0 check with nested CV, LB table of the single runs, Blend A and Blend B |
| 06 | `06_effnetv2m_crop75_training.ipynb` | E05 | EfficientNetV2-M with the central 75% crop (`train.py` + crop), used in the final blend |
| 07 | `07_eva02_base_vit_training.ipynb` | E06 | EVA-02-Base 448 px, the ViT script `train_big_vit.py` |
| 08 | `08_dinov2_large_vit_training.ipynb` | E06 | DINOv2-Large 336 px (same ViT script) |
| 09 | `09_test_restoration_oof_benchmark.ipynb` | E07 | offline checks of the channel-swap detector and the bright-sky fix |
| 10 | `10_test_restoration_inference.ipynb` | E07 | saved models predict the restored test images |
| 11 | `11_final_ensemble_blend.ipynb` | E07 | builds both final selections and checks they are identical to the submitted files |

## Runs that are in the final blend but have no notebook here

To keep the archive small, runs that only differ from a notebook above by their settings are left out:
- ConvNeXt-Small / EfficientNetV2-M runs behind pseudo label rounds 1-9 and Blends A and B: same
  code as notebook 03 (and 06 for the cropped ones); their saved test predictions are in
  `blend_inputs/predictions` and notebook 05 lists their settings and scores.
- EfficientNetV2-M crop seeds 44-45, ConvNeXt-Small full frame (4 seeds, round 7), ConvNeXt-Small
  crop with classes 0/4 oversampled: same code as notebook 06.
- EVA-02-Base full frame (seed 44) and crop (seed 43), and the second selection's DINOv2-Large
  seed 43, EVA-02-Large and DINOv3-Large: same script as notebook 07, other `RUN` settings.
- restoration of the 4,804 test images flagged by the first (6D) detector: same script as notebook 10.
- the lists of flagged test images are made with the detector code of notebook 09 applied to the
  test images; notebooks 10 and 11 load them as csv files.

## Running them again

- 05 needs the folder `blend_inputs` (saved predictions, pseudo label files, submitted csvs)
  next to it, and runs on CPU in about a minute.
- 03, 04, 06, 07, 08 and 10 are Kaggle notebooks (2x T4) and need the inputs listed in their first cells.
- 02, 09 and 11 were run locally; their paths point to files on the machine of the teammate who ran
  them (saved embeddings, model outputs), which are not in this archive.
