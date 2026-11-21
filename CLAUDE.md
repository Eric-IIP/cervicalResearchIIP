# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Research code for segmenting and recognising cervical vertebrae (C2–C6) in 2D images. The labels have 11 classes: `0` is background, odd IDs `1,3,5,7,9` are the **arches** of C2..C6, and even IDs `2,4,6,8,10` are the **bodies** of C2..C6. They run top to bottom; `CLASS_MAP` in `decoder.py` defines the mapping. Comments inherited from earlier lab code are often in Japanese.

## Environment and running

- There is no build, lint or test suite. **The Jupyter notebooks are the entry points**, and the `.py` files are modules they import.
- Use the conda environment in `myenv.yml` (Python 3.11, torch 2.3.0, tensorflow 2.16.1, albumentations, opencv, pydensecrf). The notebooks' kernel is shown as `myenv`. The repo's `.venv` has **no torch** and won't work.
- TensorFlow is still needed by `mcUnet.ipynb` and `main_stage2_only.ipynb`: their import cell pulls in legacy `DeepLearning.py`, `Filtering.py` and `Rpkg.Rmodel`, which import it. `unetExperiment.ipynb` no longer imports them.
- Data, models and results are all gitignored (`*.png`, `*.npy`, `model/`, `result/`, `result_test/`, `log/`, `checkpoint.pt`), so git history doesn't contain experiment outputs.
- To check `decoder.py` without a model, use the commented-out cells near the top of `unetExperiment.ipynb`. They feed a ground-truth one-hot as a fake softmax and measure how many pixels `decode_probs` changes, which should be ≈0.

## Main notebooks

- `unetExperiment.ipynb`: plain UNet on grayscale input (`IN_CHANNEL=1`, feature `GRY_`). This is the current focus and includes the decoder post-processing.
- `mcUnet.ipynb`: multi-channel UNet (`mcUnet.MCUNet`). Its input is a 45-channel stack of filtered images stored as `.npy` (for example `img_1006t/featureAug_raw45/30aug`). The stack is normalised with per-channel percentile clip bounds plus mean/std from `compute_stats`, and loaded with `CreateWeightImageNPY`.
- `main_stage2_only.ipynb`: trains only stage 2 on top of a pre-trained stage-1 model in `STAGE1_MODEL_DIR`. `CONF_THRESHOLD` blends the stage outputs as a residual (1.0 = pure stage 2, 0 = stage 1).
- `insights/`: analysis notebooks for Dice comparisons, label-colour visualisation and similar.

The notebooks are copy-paste siblings: helpers such as `CreateWeightImage`, `Learn_EA`, `mConv_predict`, `cal_DiceMulitple` and `cal_HD95_Multiple` are redefined in each one. A fix in one notebook has to be carried over to the others by hand.

## Experiment pipeline (shared notebook structure)

1. **First cell = experiment config.** It sets `OUTPUT_DIR` (named `YYYYMMDD-<description>`), `N_BLOCK`, `LR`, `IN_CHANNEL`, `TWO_STAGE` (unetExperiment only: also train/test unet2), `AUGMENTED` / `AUGMENTATION` (30 augmented copies per case), `CROSS_VAL` / `N_SPLIT` (4), `BUFFERED` and `CRITERION`, which is a loss from `customLoss.py`.
2. **Data** lives in `img_1006t/`: `original/`, `feature/`, `labeled/` and the augmented versions `originalAug/`, `featureAug/`, `labelAug/<N>aug/`. Case names look like `N<group>-<case>`, and augmented copies add `-<k>` (for example `N1-2-17`). `dataArrange.dataRearrange1` reorders augmented names.
3. **Splits** use `StratifiedKFold` on the first two characters of the name (the `N<group>` prefix). Each fold's training set is split again into train and val (25%). There is also an optional stage-1/stage-2 training split.
4. **Two-stage model.** `unet1` maps the image to 11-class logits. `unet2` is a "correction network": it takes unet1's 11-channel output and returns refined 11-class logits. Training is `Learn_EA`, which uses `trainer2.Trainer2` with `pytorchtools.EarlyStopping`. Checkpoints are saved to `model/<OUTPUT_DIR>/unet{1,2}_fold_{k}.pt`.
5. **Post-processing** in `mConv_predict`:
   - dense CRF via `denseCRF.noiseReduction`, written to a `crf/` subfolder;
   - `decoder.decode_probs`. Its row-by-row dynamic programming only allows vertebra levels to stay the same or increase going down. It keeps the network's background/body/arch decision and changes only the level. Key parameters are `beta` (cost of switching level) and `sigma_x` (horizontal blur of the log-probabilities).
6. **Evaluation** writes Dice, HD95, ASD, CCD and pixel fixed/broken counts as CSVs under `result_test/<OUTPUT_DIR>/`, for raw, CRF and decoder outputs. These CSVs use `mode='a'`, so re-running with the same `OUTPUT_DIR` **appends duplicate rows**. Change `OUTPUT_DIR` for every new run.

## Model and loss modules

- `unet.py` (`UNet`), `unetNew.py` (`UNetC`) and `mcUnet.py` (`MCUNet`) are near-duplicate files. Each has its own copy of the building blocks (`DownBlock`, `UpBlock`, `CoordConv`, `autocrop`, …), so changing a block in one file doesn't affect the others. The foveated conv variants come from `foveation.py`.
- `customLoss.py` holds all experimental losses: Dice/DiceCE, Focal, Tversky/TverskyCE, Boundary, Hausdorff, Combined, and `SpatialConsistencyLoss`/`V2`. The spatial-consistency losses penalise neighbouring pixels from non-adjacent classes; `gap` sets which class IDs count as adjacent. `Stage2Loss` = Focal + SpatialConsistency, and is the current `CRITERION`.
- `customdatasets.py` defines `SegmentationDataSet0..5`, which differ in how they load data (in-memory arrays vs. paths).
- `transformations.py` provides `ComposeDouble` / `FunctionWrapperDouble` pipelines (`create_dense_target`, `normalize_01`, albumentations wrappers).
- `Filtering.py`, `MCtool/RFilter.py` and `Rpkg/Rfund/InputFeature.py` generate the filtered feature images (the `InputFeature` enum) that the multi-channel input uses.
