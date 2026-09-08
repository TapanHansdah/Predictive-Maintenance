# Turbofan Remaining Useful Life (RUL)

A reproducible machine-learning project using the NASA C-MAPSS turbofan
simulation dataset. The current milestone covers raw-data validation,
exploratory analysis, leakage-aware preprocessing, and export of training
arrays. Model training is intentionally left for the Kaggle notebook/runtime.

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

On Kaggle, add the extracted dataset as an input, clone/upload this repository,
and install the package with `!pip install -e /kaggle/working/pro_py_med` (use
the actual repository directory if it has a different name). Kaggle commonly
has the required scientific Python packages preinstalled.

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
5. Creates trailing sensor windows and capped RUL labels. Short trajectories
   are left-padded by repeating their first observation.
6. Creates one final window per test engine and pairs it with the supplied true
   test RUL.

The NPZ contains `x_train`, `y_train`, `x_validation`, `y_validation`,
`x_test`, `y_test`, and `test_engine_ids`. Feature tensors have shape
`(samples, window_size, features)`; labels are cycle counts. The JSON metadata
records the split, feature names, and train-only scaler parameters.

Kaggle example:

```bash
python -m cmapss_pipeline.eda \
  --data-dir /kaggle/input/<dataset-name>/CMAPSSData \
  --output-dir /kaggle/working/outputs/eda

python -m cmapss_pipeline.preprocess \
  --data-dir /kaggle/input/<dataset-name>/CMAPSSData \
  --output /kaggle/working/fd001_windows.npz \
  --metadata /kaggle/working/fd001_metadata.json
```

## Validation

Run the focused preprocessing tests from the repository root:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Milestones

- [x] Repository setup and dataset contract
- [x] Reproducible EDA and data-quality checks
- [x] Engine-wise validation split and leakage-aware preprocessing
- [ ] Train and compare regression models on Kaggle
- [ ] Export the selected model to ONNX
- [ ] Add a C++ ONNX Runtime inference client and latency benchmark
- [ ] Document evaluation results and limitations
