# Gravity Trade

Predict bilateral export values from CEPII Gravity data. The project compares a Gaussian spline GLM with country effects and LightGBM on held-out country pairs.

## Reproduce the analysis

Install [Pixi](https://pixi.sh/latest/installation/), open a terminal in the extracted project folder, and run:

```sh
pixi install --locked
pixi run --locked prepare
pixi run --locked train
pixi run --locked test
```

The first preparation downloads the pinned CEPII archive, checks its SHA-256 checksum, and writes `data/gravity.parquet`. If automatic downloading is unavailable, obtain `Gravity_csv_V202211.zip` from the [CEPII Gravity data download](https://www.cepii.fr/DATA_DOWNLOAD/gravity/data/Gravity_csv_V202211.zip) and place the ZIP directly in `data/raw/` before running `prepare`. To change only model hyperparameters, edit `config.yaml` and run `train` again.

To run the EDA, use `pixi run --locked notebook` and open `notebooks/eda_cleaning.ipynb` in JupyterLab. A copy with saved outputs is in `notebooks/executed/`.

## Find the outputs

| Location | Contents |
| --- | --- |
| `results/metrics.csv` | Final held-out country-pair metrics |
| `results/cv_glm.csv`, `results/cv_lgbm.csv` | Cross-validation results used to select parameters |
| `results/predicted_actual.png`, `results/pdp.png` | Prediction comparison and partial dependence plots |
| `results/design.json`, `results/run_manifest.json` | Split and selected parameters, source revision, configuration, input checksum, and training duration |
| `src/gravity_trade/`, `tests/` | Installable source package and automated tests |

A submission archive may include a `reference_results/` snapshot for inspection before running the code. Each new run writes to `results/`. First-time setup, download and preparation add time beyond the training duration. The optional tracking environment can log a training run via `pixi run --locked -e tracking train-tracked`.
