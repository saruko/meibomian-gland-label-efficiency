# Label efficiency of foundation models for meibomian gland segmentation

[日本語版 README](README.ja.md)

This repository holds the code, the frozen analysis plan and the results for a study that asks how many annotated meibography images are needed to train a meibomian gland segmentation model. On the public MGD-1K data set, it compares four models trained with 10, 25, 50, 100 and all training images (five random subsets per size):

- M1: nnU-Net v2 (2D), trained from scratch
- M2: U-Net with an ImageNet ResNet34 encoder
- M3: SAM 2.1 (Hiera-Base+) fine-tuned with LoRA
- M4: DINOv2 (ViT-B with registers) fine-tuned with LoRA and a light decoder

Besides segmentation accuracy (Dice and other overlap measures), the study evaluates the gland area ratio and an automated meiboscore derived from the predicted masks, and applies the trained models without retraining to the external CAMG data set.

A manuscript describing this work is in preparation. The citation will be added here once it is published.

## Contents

| Path | Contents |
| --- | --- |
| `analysis_plan.md` | Analysis plan (in Japanese), frozen on 2026-10-15 before any trained model was evaluated on the test data, with the record of deviations at the end |
| `src/` | Data checks, data splits, training, inference, evaluation, statistics and plotting |
| `tests/` | Unit tests on synthetic data (`pytest`) |
| `results/` | Result tables (CSV and JSON), including per-image metrics |
| `requirements.txt`, `requirements-freeze.txt` | Packages, and the exact versions used for the analysis |

The repository contains no images, masks, meiboscores, model weights, checkpoints or predicted masks. Result files that would reproduce data-set labels (the data inventory with meiboscores, and the per-image gland area ratios of MGD-1K and CAMG) are also left out. Obtain the data sets and weights from their original sources (see below).

## Frozen analysis plan

The hypotheses, the ten primary comparisons with Holm adjustment, the equivalence margin of ±0.02 in Dice and the sensitivity analyses were fixed in `analysis_plan.md` on 2026-10-15, after a pilot on the validation set only. The SHA-256 of the frozen version is:

```
92beaea119ab9a9978127d659c4c43a4bd320afaf5443b422684f833014f1284
```

The file in this repository does not reproduce that hash, for three reasons:

1. Changes after freezing were appended under the heading 「逸脱の記録」 (record of deviations), as the plan requires.
2. Local folder paths on the authors' computers were replaced by placeholders such as `<PLAN2_DATA>` before publication.
3. Appendix A, a draft letter to the creators of MGD-1K, and the two references to it were removed before publication.

No other text was changed.

The file is stored with Windows line endings (CRLF), and `.gitattributes` keeps them unchanged on checkout.

## Environment

- Python 3.12; tested with PyTorch 2.11.0+cu128 on Windows 11 with one NVIDIA RTX 5080. Some nnU-Net runs were done on Google Colab (Tesla T4); see `results/colab_plans.csv` and the record of deviations.
- Install PyTorch with CUDA first, then the packages in `requirements.txt`. `requirements-freeze.txt` lists the exact versions used.

## Data and weights

Large files live outside the repository, in the folder named by the environment variable `PLAN2_DATA`. The scripts stop if it is not set. Intermediate outputs (`processed/`, `nnunet/`, `checkpoints/`, `preds/`, `preds_val/`) are written under the same folder.

| Item | Source | Place under `$PLAN2_DATA` |
| --- | --- | --- |
| MGD-1K (1,000 infrared meibography images, gland and eyelid masks, meiboscores) | https://github.com/MGD1K/MGD1k (`git lfs clone`; analysed at commit `b7e3ec9`) | `raw/Expore MGD1k Dataset/` |
| CAMG (external data set) | figshare, doi:10.6084/m9.figshare.27601101 (version 7) | `CAMG dataset/` |
| SAM 2.1, DINOv2, SAM, MedSAM weights | Hugging Face `facebook/sam2.1-hiera-base-plus`, `facebook/dinov2-with-registers-base`, `facebook/sam-vit-base`, `wanglab/medsam-vit-base` | downloaded automatically to the Hugging Face cache |

The folder names under `raw/` keep the spelling used by the distributor. Follow the terms of use of each data set and cite the original papers (see `LICENSE-CC-BY-4.0.md`).

## Reproducing the analysis

Run the scripts from `src/` with `PLAN2_DATA` set (PowerShell: `$env:PLAN2_DATA = "D:\data\plan2"`).

```bash
export PLAN2_DATA=/path/to/plan2_data
cd src
```

1. **Data checks and splits.**
   - `python p2_verify_data.py` checks image counts, sizes, file names, mask values and the meiboscore table, and stops if any check fails.
   - `python p2_split.py` splits the data at the group level (test 20%, validation 10%, training 70%) and draws the training subsets.
   - `python p2_prepare.py` crops each image to its eyelid and writes the nnU-Net data sets.
   - `python -m pytest ../tests` runs the unit tests.
2. **Pilot** (validation set only). `python p2_pilot.py --models unet sam2 dino --nnunet` selects the number of iterations. The chosen values are fixed in `p2_config.ITERS`.
3. **Zero-shot baselines.** `python p2_zeroshot.py --split test` runs SAM, MedSAM and SAM 2.1 without training.
4. **Training and inference** (21 conditions per model).
   - nnU-Net: `python p2_nnunet.py --n N --seed s --split test` for each condition.
   - M2 to M4: `python p2_main.py --models unet sam2 dino`, which calls `p2_train.py` and `p2_predict.py` and skips finished conditions. It runs only when the plan is marked as frozen.
5. **Evaluation and statistics.**
   - `python p2_metrics.py --split test` computes the per-image metrics.
   - `python p2_clinical.py` computes the gland area ratio, the meiboscore cut-offs and the agreement with the graders.
   - `python p2_stats.py` runs the primary comparisons (2,000 group-level bootstrap replicates) and the secondary analyses.
   - `python p2_tables.py` writes the summary tables, including the sensitivity analyses.
6. **Sensitivity analyses.**
   - Automatic eyelid masks: `python p2_nnunet.py --eyelid`, then `python p2_prepare.py --autolid`, then the training and inference commands with `--autolid` for N = 50 and all images, then `python p2_metrics.py --split test` and `python p2_clinical.py --autolid`.
   - nnU-Net with 1,000 epochs: `python p2_nnunet.py --n full --seed 0 --split test --epochs 1000`.
7. **External data.** `python p2_camg.py` applies the trained models to CAMG.
8. **Plots.** `python p2_plot.py` draws the figures in `figures/`.

GPU results can differ slightly between hardware and library versions.

## Main result files

| File | Contents |
| --- | --- |
| `primary_comparisons.csv` | The ten primary comparisons (M3 and M4 against M1 at each training-set size) with Holm-adjusted p values |
| `label_efficiency.csv`, `min_n.csv` | Mean metrics by model and training-set size, and the smallest size that comes within 0.02 Dice of full-data nnU-Net |
| `secondary_comparisons.csv`, `strata.csv` | Secondary comparisons and results by eyelid and meiboscore |
| `icc_bland_altman*.csv` | Agreement of the gland area ratio (ICC(2,1) and Bland–Altman) |
| `meiboscore_agreement*.csv`, `meiboscore_cutpoints.json` | Agreement of the automated meiboscore with the graders, and the cut-offs |
| `per_image_metrics*.csv` | Per-image metrics of every model and condition |
| `table_s_sensitivity.csv`, `*_autolid.csv` | Sensitivity analyses |
| `camg_qc.csv`, `camg_summary.csv` | External data: image–mask alignment check and summary results |
| `pilot_*.csv`, `train_log.csv`, `infer_time.csv`, `table3_compute.csv` | Pilot, training logs and computational cost |

## License

- Source code (`src/`, `tests/`): MIT License (`LICENSE`).
- Analysis plan and results (`analysis_plan.md`, `results/`): CC BY 4.0 (`LICENSE-CC-BY-4.0.md`).
- CC BY 4.0 covers only the material created for this study. MGD-1K and CAMG remain under their distributors' terms. nnU-Net, SAM 2.1, DINOv2, SAM, MedSAM and their weights are not included and are subject to their own licenses.
