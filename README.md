# SpectraRet-Code

Code for *SpectraRet: A Spectral CNN–Transformer Architecture for Multi-Task Retinal Disease
Classification*. A fixed segmenter masks the fundus photograph, a fixed lifting decomposition (LSD)
splits it into four spatial-frequency bands, a frozen MobileNetV2 reads bands 1–3 and a fine-tuned
SwinECAT reads bands 3–4, and the averaged band tokens feed DR, glaucoma and AMD heads.

The code is TensorFlow 2.17 with Keras 3, the framework named in the paper. Everything runs
from `main.py`; `python main.py --help` lists the commands, and every module under
`spectraret/` begins with the paper section it implements.

## Install

```bash
pip install -r requirements.txt        # tensorflow 2.17, keras 3, numpy<2, pillow, scipy, scikit-learn,
                                       # opencv-python, PyWavelets, matplotlib
```

Keras has no ImageNet Swin-V2-Tiny (the SwinECAT stream) or ViT-B/16 (XV-AMD), so both are
implemented in Keras layer for layer like torchvision's models, and torchvision's ImageNet
weights are converted once. This is the only step that needs PyTorch:

```bash
pip install torch torchvision          # only for the conversion
python tools/convert_torchvision_weights.py --model swin_v2_t --verify   # -> ~/.keras/spectraret/
python tools/convert_torchvision_weights.py --model vit_b_16 --verify    # only for XV-AMD
```

`--verify` checks that the Keras model reproduces torchvision's output (Swin-V2-T: max
difference 2e-5). Set `$SPECTRARET_WEIGHTS` to keep the files elsewhere. All other ImageNet
weights (MobileNetV2 and the ten frozen CNNs) come from `keras.applications`.

```bash
python main.py demo                    # self-test of every module on random tensors (no data needed)
```

`cohort`, `check-splits`, `labelme`, `prestudy`, `stats` and figures 2 and 5–8 run without TensorFlow.

## Data formats

| File | Columns | Used by |
|---|---|---|
| inventory CSV | `image, source, task, label [, centre]` – original labels (`Level 3`, Messidor `2`, ICDR `4`, CDR `0.42`, `dry`) | `cohort`, `probe` |
| grading CSV (one per fold) | `image, split, DR, Glaucoma, AMD` – 0-based grades, empty = unlabelled | training and studies |
| segmentation CSV | `image, split, mask, group` – 16-bit bit-mask PNG, `group` = DR / AMD / Glaucoma | Stage 1, `localize`, `joint` |
| pre-study CSV | `image, collection, source [, centre]` | `prestudy` |

`python main.py cohort` applies the Table 4 encodings, groups images by file stem, makes five
stratified folds with 15% of each training fold held out for validation, and writes grading CSVs.
`python main.py labelme` turns LabelMe polygons into the Stage 1 masks.

## Reproducing the paper

| Paper | Command | Module |
|---|---|---|
| §3.2–3.3, Table 4: label encoding, grouped folds, split check | `cohort`, `check-splits` | `cohort.py` |
| §3.2, Table 2: linear-probe screening | `probe` | `probe.py` |
| §4, Table 5, Fig. 2, gate P0: spectral pre-study | `prestudy`, `figure --fig 2` | `prestudy.py` |
| §5.4: Stage 1 modified DeepLabV3+ | `train-seg` | `segmentation.py`, `train.py` |
| §5.1–5.5, Fig. 3: final model | `train`, `cv --preset final` | `model.py` and the modules it connects |
| §5.3: raw-image dual-stream control, inverted and all-CNN arms | `cv --preset raw_control / inverted / all_cnn` | `config.py` |
| §5.6: learnable LSD, CSF, learned DSR, compact transformer, CORAL, faithfulness loss | presets `learnable_lsd`, `full`, `earlier_*`, `coral`; `--lambda-faith` | `config.py`, `losses.py`, `heads.py`, `compact_transformer.py` |
| §6.3, Table 11: gate P1 (small CNN, 160 px) | `cv --kind gate_p1 --mode raw/fixed/learnable` | `gate_p1.py` |
| §6.3, Table 12: P2–P4 cascade on the earlier model | `cv --preset earlier_no_spectral / earlier_fixed_lsd / earlier / earlier_csf / earlier_dsr / earlier_inverted_dsr / earlier_swap_clean --select-on qwk` | `config.py` |
| §6.1, Tables 9–10: ten frozen CNNs | `cv --kind frozen --backbone <name> --seeds 0 1 2` | `baselines/frozen_cnn.py` |
| §6.1: SwinECAT, MedViT V2, MSTNet, AES-Net, XV-AMD | `cv --kind finetune --model <name>` | `baselines/` |
| §6.2–6.3: bootstrap CIs, Wilcoxon + Holm, gate rule, Friedman / Nemenyi | `stats` | `stats.py` |
| §5.7, §6.5, Tables 17–18: SAM-X, band IG, band deletion | `explain` (one checkpoint per fold) | `samx.py`, `studies.py` |
| §6.5, Table 18: localisation, sanity and stability checks | `localize` | `xai.py`, `studies.py` |
| §5.8, §7.3, Tables 13–14, Fig. 7: uncertainty heads | `uncertainty`, `figure --fig 7` | `uncertainty.py`, `studies.py` |
| §7.3: MC dropout in the Stage 1 decoder | `seg-uncertainty` | `seg_uncertainty.py` |
| §7.7, Tables 20–21: joint grading and segmentation (C1, C2, C3, C3a) | `joint` | `joint.py` |
| §6.4, Tables 15–16: single-source checks, transfer, external evaluation | `cv` on a single-source CSV, `external` | `external.py` |
| §6.6, Table 19, Fig. 8: parameters, MACs, CPU throughput | `cost`, `figure --fig 8` | `cost.py` |
| Fig. 4: band images and band frequency responses | `figure --fig 4 --images ...` | `figures.py` |
| Figs. 5–6: model ranking, forest plot | `figure --fig 5 / 6` | `figures.py` |

A typical final-model comparison (five folds, two seeds):

```bash
python main.py cohort --inventory inventory.csv --out folds
python main.py train-seg --csv seg.csv --out runs/stage1
python main.py cv --folds "folds/fold_*.csv" --seeds 0 1 --arm final --preset final \
                  --seg-ckpt runs/stage1/stage1_best.weights.h5 --out runs/cv
python main.py cv --folds "folds/fold_*.csv" --seeds 0 1 --arm raw_control --preset raw_control --out runs/cv
python main.py cv --folds "folds/fold_*.csv" --seeds 0 1 --arm swinecat --kind finetune --model swinecat --out runs/cv
python main.py stats --runs runs/cv/runs.csv --reference raw_control --out runs/cv/stats.json
```

Checkpoints are Keras weight files: `stage1_best.weights.h5` (Stage 1) and `best.weights.h5`
with its configuration in `best.json` (Stage 2); `--ckpt` takes either file.

## Notes on the implementation

- Framework: TensorFlow 2.17 / Keras 3 throughout, channels-last tensors, custom training loops
  with `tf.GradientTape` and compiled steps. MACs are counted with the TensorFlow profiler;
  attention is written with plain matmuls so the profiler counts it.
- Parameter counts follow the Keras convention (BatchNorm statistics included). The ten frozen
  CNNs (`keras.applications`) reproduce Table 19 exactly, and so does the earlier-model cascade
  (2.69 / 3.16 / 4.22 / 4.28 M total; 0.43 / 0.90 / 1.96 / 2.02 M trained).
- Memory: the final model fine-tunes Swin-V2-T on two bands per image. On a 16 GB CPU machine,
  Stage 2 at batch 16 ran out of memory in our test, while batch 8 trained; the paper's batch 32
  needs more RAM (or a GPU).
- MedViT V2, MSTNet and AES-Net are rebuilt in Keras from their papers' descriptions, with widths
  chosen to match the Table 19 parameter counts (29.50 M, 17.90 M and 20.96 M against 29.57 M,
  17.88 M and 20.81 M). They are not the original authors' code. XV-AMD is an ImageNet ViT-B/16
  (85.8 M).
- Choices the paper leaves open, documented in the code: the formula of the faithfulness loss; the
  earlier no-spectral control (frozen CNN on the raw image, no transformer stream); CSF being part
  of the first inverted arm; the MC-dropout rate of the Stage 1 decoder variant (default 0.2); and
  the pointing-game tolerance (default 0 px).
- The blinded clinician rating of explanations (Table 18) is a human study and has no code.
