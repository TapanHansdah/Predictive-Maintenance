# Turbofan Remaining Useful Life (RUL)

A reproducible neural-network project using the NASA C-MAPSS turbofan
simulation dataset. It covers raw-data validation, exploratory analysis,
leakage-aware preprocessing, recurrent-model comparison, and downloadable model
artifacts.

## Dataset

Use the official **C-MAPSS FD001** subset. It contains run-to-failure training
trajectories, truncated test trajectories, and one true RUL value per test
engine. Download the dataset from NASA's Prognostics Center of Excellence data
repository and extract `CMAPSSData` into `data/raw/`, or point the commands
below at the directory containing the files.

Required files:

- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

FD001 is a sensible first subset: it has one operating condition and one fault
mode, so the project can focus on sound time-series preparation and evaluation
before expanding to the harder subsets.

## Setup

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -e .
```

For Kaggle, add the extracted C-MAPSS dataset as a notebook input and upload or
clone this repository to `/kaggle/working/pro_py_med`. Install the project and
its training dependency in a notebook cell:

```python
%pip install -e "/kaggle/working/pro_py_med[train]"
```

## 1. Run exploratory data analysis

```bash
python -m cmapss_pipeline.eda \
  --data-dir data/raw \
  --output-dir outputs/eda
```

The EDA command validates the three files and writes a JSON summary plus plots
for engine trajectory lengths, sensor distributions, and sensor correlations.
For Kaggle, replace `data/raw` with the dataset's input directory, for example
`/kaggle/input/<dataset-name>/CMAPSSData`.

## 2. Prepare model-ready arrays

```bash
python -m cmapss_pipeline.preprocess \
  --data-dir data/raw \
  --output data/processed/fd001_windows.npz \
  --metadata data/processed/fd001_metadata.json \
  --window-size 30 \
  --rul-cap 125 \
  --validation-fraction 0.2 \
  --seed 42
```

Preprocessing does the following:

1. Parses and validates the fixed-width whitespace-separated records.
2. Removes sensor columns that are constant in the training trajectories.
3. Splits complete training engines into training and validation groups.
4. Fits feature scaling on training engines only, then applies it to validation
   and test data.
5. Creates trailing sensor windows and capped RUL labels for training.
6. Simulates truncated run-to-failure validation trajectories by sampling five
   pre-failure windows per held-out engine. This matches the fact that test
   engines stop before failure, unlike the complete training trajectories.
7. Creates one final window per test engine and pairs it with the supplied true
   test RUL. Short trajectories are left-padded by repeating their first
   observation.

The NPZ contains `x_train`, `y_train`, `x_validation`, `y_validation`,
`validation_engine_ids`, `x_test`, `y_test`, and `test_engine_ids`. Feature
tensors have shape `(samples, window_size, features)`; labels are cycle counts.
The JSON metadata records the split, feature names, and train-only scaler
parameters.

Kaggle example:

```bash
!python -m cmapss_pipeline.eda \
  --data-dir /kaggle/input/<dataset-name>/CMAPSSData \
  --output-dir /kaggle/working/outputs/eda

!python -m cmapss_pipeline.preprocess \
  --data-dir /kaggle/input/<dataset-name>/CMAPSSData \
  --output /kaggle/working/fd001_windows.npz \
  --metadata /kaggle/working/fd001_metadata.json
```

## 3. Tune and train recurrent models

After preprocessing, run the following locally or in a Kaggle notebook. The
`--tune` option compares eight LSTM/GRU size and dropout configurations using
validation only, then evaluates the selected configuration on the official test
set once. Training standardizes RUL targets using training labels only and
converts predictions back to cycles for validation, test metrics, and ONNX
inference. Early stopping selects the best epoch within each training trial.

```python
python -m cmapss_pipeline.train \
  --arrays data/processed/fd001_windows.npz \
  --metadata data/processed/fd001_metadata.json \
  --output-dir outputs/tuned_recurrent \
  --tune \
  --max-epochs 60 \
  --patience 8 \
  --seed 42
```

For Kaggle, change the array, metadata, and output paths to the corresponding
`/kaggle/input/...` and `/kaggle/working/...` locations, and prefix the command
with `!`.

The Kaggle output directory `/kaggle/working/rul_artifacts` contains:

- `best_model.pt`: best-validation recurrent model weights, model/training
  configuration, and the feature/scaler metadata needed to reproduce
  preprocessing.
- `best_model.onnx`: exported, schema-validated batch-one model for the planned
  per-engine C++ ONNX Runtime inference client.
- `preprocessing_metadata.json`: feature order and training-only scaler values
  for applying the same preprocessing at inference time.
- `metrics.json`: validation and test metrics.
- `training_history.csv`: per-epoch training and validation results.
- `tuning_results.json` and `trials/`: validation-only comparison results when
  `--tune` is specified. Trial metrics do not include official test results.
- `validation_predictions.csv`: per-simulated-truncation validation results.
- `test_predictions.csv`: predicted and true test RUL for each engine.

Save a Kaggle notebook version with outputs enabled, then download
`best_model.pt`, `best_model.onnx`, and `preprocessing_metadata.json` from the
notebook's output files.

## 4. Run C++ ONNX inference

The C++ command reads the raw whitespace-separated C-MAPSS test file, applies
the feature selection and scaling stored in `preprocessing_metadata.json`,
predicts one RUL value per engine, and optionally benchmarks batch-one CPU
latency. The repository root is a CMake project so it can be opened directly in
CLion. Its `windows-vcpkg` preset uses MSVC, installs the C++ dependencies with
vcpkg, and copies the ONNX Runtime DLL next to the executable.

### Prepare Windows and vcpkg

1. Install Visual Studio 2022 Build Tools with **Desktop development with
   C++**, including the MSVC compiler and a Windows SDK. CLion must have a
   Visual Studio toolchain configured under **Settings > Build, Execution,
   Deployment > Toolchains**.
2. Clone and bootstrap vcpkg in PowerShell:

```powershell
git clone https://github.com/microsoft/vcpkg.git "$env:USERPROFILE\vcpkg"
& "$env:USERPROFILE\vcpkg\bootstrap-vcpkg.bat"
setx VCPKG_ROOT "$env:USERPROFILE\vcpkg"
```

Restart CLion after setting `VCPKG_ROOT` so it receives the updated
environment.

### Configure and build in CLion

1. Open the repository root (the folder containing this README) as the CLion
   project.
2. In the CMake profile selector, choose **Windows x64 (MSVC + vcpkg)**. If
   prompted, select the Visual Studio toolchain. CMake will configure the
   project and vcpkg will install `onnxruntime` and `nlohmann-json`.
3. Build the `rul_infer` target.
4. Create or edit the `rul_infer` run configuration. Set the working directory
   to the repository root and use these program arguments:

```text
--model outputs\tuned_recurrent\best_model.onnx --metadata outputs\tuned_recurrent\preprocessing_metadata.json --data data\raw\test_FD001.txt --output outputs\cpp_predictions.csv --benchmark-runs 1000
```

The executable writes `engine_id,predicted_rul` rows and reports mean, median,
and p95 inference latency. After a successful build and run, check that C++ and
Python ONNX predictions agree within tolerance:

```powershell
python -m pip install -e ".[inference]"
python -m cmapss_pipeline.verify_cpp_parity `
  --model outputs\tuned_recurrent\best_model.onnx `
  --arrays data\processed\fd001_windows.npz `
  --predictions outputs\cpp_predictions.csv
```

## Results

The local tuning run selected a one-layer GRU
(32 hidden units, 0.2 dropout). On the fixed FD001 engine split, it obtained
validation RMSE **13.38 cycles** / MAE **9.72**, and official test RMSE
**15.45 cycles** / MAE **11.70**. These are a reproducible project result, not a
claim of state-of-the-art performance; results can vary with validation split,
seed, and hardware.

## Validation

Run the unit tests from the repository root:

```bash
python -m pip install -e ".[train]"
python -m unittest discover -s tests -v
```

## Milestones

- [x] Repository setup and dataset contract
- [x] Reproducible EDA and data-quality checks
- [x] Engine-wise split with simulated engine censoring for validation
- [x] LSTM/GRU training, validation-only tuning, and final test evaluation
- [x] ONNX export in the training pipeline
- [x] C++ ONNX Runtime inference and latency benchmark implementation
- [x] Document evaluation results and limitations
- [ ] Build and run the C++ program on a machine with CMake, vcpkg, and a C++ compiler
