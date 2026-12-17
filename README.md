# Gravity Trade

This project predicts how much one country exports to another in a given year. One observation is an exporter, an importer and a year between 1996 and 2020. The target is the natural log of positive recorded exports (BACI, thousand US dollars). The predictors come from the CEPII Gravity database (release V202211): lagged GDP and population, distance, shared borders, language and colonial history, trade agreements, and similar variables.

Two models are compared:

- a Gaussian GLM with spline terms and exporter and importer effects;
- LightGBM, a gradient-boosted tree model.

Both are evaluated on country pairs that never appear in training, so the scores measure how well the models predict trade for new combinations of countries.

## How the project fits together

The project runs in two commands. `prepare` turns the raw CEPII archive into a clean modelling table, and `train` tunes, fits and evaluates both models on that table.

```text
CEPII archive ──prepare──▶ data/gravity.parquet ──train──▶ results/model_results/
(data/raw/)        │                                        models, tables and figures
                   └── same cleaning as the EDA notebook, which also writes results/eda/
```

| Step | Command | Reads | Writes |
| --- | --- | --- | --- |
| 1. Install | `pixi install --locked` | `pixi.toml`, `pixi.lock` | The project environment in `.pixi/` |
| 2. Prepare the data | `pixi run --locked prepare`, or run the EDA notebook | `data/raw/Gravity_csv_V202211.zip` (downloaded on first use, about 207 MB) | `data/gravity.parquet`; `results/model_results/cleaning.csv` and `features.csv`. The notebook also writes `results/eda/` |
| 3. Train and evaluate | `pixi run --locked train` | `data/gravity.parquet`, `config.yaml` | Fitted models, results and figures in `results/model_results/` |
| 4. Log the run (optional) | `pixi run --locked -e tracking track` | `results/model_results/` | `results/model_results/mlflow.db` and `mlflow_artifacts/` |

## 1. Set up the project

1. Extract the project ZIP.
2. Install [Pixi](https://pixi.sh/latest/installation/) if you do not already have it. The project needs Pixi 0.86 or newer, so if Pixi is already installed, update it first:

   ```sh
   pixi self-update
   ```

   Check the result with `pixi --version`. The project has been installed successfully with Pixi 0.86.0 and 0.87.0; Pixi 0.81.0 rejects the lock file with `lock file not up-to-date with the workspace`. If Pixi was installed through a package manager such as Homebrew, `self-update` is not available: update it there instead (for example `brew upgrade pixi`), or reinstall it from the link above.
3. Open a terminal and move into the project folder, the one containing `pixi.toml` and this README. For example:

   ```sh
   cd ~/Downloads/Gravity-Trade
   ```

   In VS Code, you can instead open the project folder and press `` Ctrl+` `` to open a terminal that already starts there.
4. Install the project's locked environment. Every later command is run from this folder.

   ```sh
   pixi install --locked
   ```

## 2. Prepare the data

There are two routes to the same prepared data. Use either one.

**Command line.** Run:

```sh
pixi run --locked prepare
```

**EDA notebook.** The notebook explains the raw data, the feature selection and every cleaning step, and ends by saving the prepared data. It is stored with its outputs, so you can [read it](notebooks/executed/eda_cleaning.ipynb) without running anything. To run it yourself, start JupyterLab:

```sh
pixi run --locked notebook
```

Then open `notebooks/executed/eda_cleaning.ipynb` and choose **Run → Run All Cells**. This replaces the saved outputs with your own run. When it finishes, stop JupyterLab by pressing `Ctrl+C` in its terminal, so the terminal is free for the next step.

On first use, both routes download the pinned CEPII archive (about 207 MB) to `data/raw/` and verify its SHA-256 checksum. Later runs reuse the verified file. If the automatic download fails, download the [pinned CEPII archive](https://www.cepii.fr/DATA_DOWNLOAD/gravity/data/Gravity_csv_V202211.zip) yourself, save it as `data/raw/Gravity_csv_V202211.zip` without unzipping it, and run the step again.

Both routes write the same files: `data/gravity.parquet`, plus `cleaning.csv` (rows left after each cleaning step) and `features.csv` (the feature dictionary) in `results/model_results/`.

## 3. Train and evaluate the models

Once `data/gravity.parquet` exists, run:

```sh
pixi run --locked train
```

To prepare the data and train the models in one go, run `pixi run --locked all` instead of steps 2 and 3.

Training and evaluation took about 19 minutes in a verified run on an Apple M5 Pro Mac with LightGBM limited to 4 threads (`lgbm.threads` in `config.yaml`). The terminal prints the progress of each step.

Inside `train`, the steps run in this order:

1. Split the data by country pair: every year and both trade directions of a pair go to the same side. About 20% of pairs are held out for testing.
2. Tune each model on 40% of the training pairs with three-fold cross-validation grouped by pair. The GLM uses a grid search and LightGBM an Optuna search with early stopping.
3. Refit both models with the selected settings on all training rows.
4. Score them on the held-out pairs, next to simple baselines (training mean, year means, a core gravity regression and a linear GLM). The linear GLM has no splines, enters year as a number rather than as categories and is tuned separately, so its gap to the spline GLM is not due to the splines alone.
5. Write diagnostics: a bootstrap interval for the difference between the models, errors by year and subgroup, calibration, feature importance, partial dependence and other model explanations.
6. Run robustness checks: a feature ladder, a temporal check, monotone constraints, an additive LightGBM without interactions and a Poisson (PPML) model. The temporal check and the random row split reuse the hyperparameters chosen in step 2, whose tuning sample includes 2016–2020 rows of other pairs, so they are sensitivity checks under fixed settings rather than independently tuned out-of-time or random-split benchmarks.
7. Write `run_manifest.json` last. It records the code revision, settings, a checksum of the prepared data and the run time, so it only exists if the whole run finished.

To try different settings, edit [config.yaml](config.yaml) and run `train` again. Run `prepare` again only if you change the data or the cleaning rules. Each run overwrites files of the same name in `results/model_results/`, so copy any results you want to keep first.

## 4. Read the results

All outputs of `prepare` and `train` are in `results/model_results/`. The table groups them by stage; file names in the groups after **Data** are relative to that folder.

| Path | What it contains |
| --- | --- |
| **Data** | |
| `data/raw/Gravity_csv_V202211.zip` | Verified source archive |
| `data/gravity.parquet` | Cleaned modelling data |
| `results/eda/` | Figures and tables generated by the EDA notebook |
| **Cleaning and features** (written by `prepare`) | |
| `cleaning.csv` | Rows left after each cleaning step |
| `features.csv` | Feature dictionary, including each feature's missing share |
| **Split and tuning** (training data only) | |
| `design.json` | Split sizes, selected settings of each model and their cross-validation MSE |
| `cv_glm.csv`, `cv_glm_linear.csv` | Grid-search scores of every candidate setting for the spline GLM and the linear GLM |
| `cv_lgbm.csv` | Every Optuna trial: parameters, fold MSEs, trees chosen by early stopping, and whether the trial was pruned |
| `search_history.png` | The LightGBM search, trial by trial |
| `learning_curve.csv`, `learning_curve_stops.csv`, `learning_curve.png` | Training and validation loss over 3,000 trees, and where each early-stopping rule would stop |
| **Fitted models** | |
| `glm.joblib`, `lgbm.joblib` | Fitted model pipelines; see below for how to predict with them |
| **Held-out performance** | |
| `metrics.csv` | R², MSE, RMSE, MAE, bias and normalised Gini of both models and the baselines |
| `bootstrap.csv` | MSE difference between the GLM and LightGBM, with a 95% interval from resampling held-out pairs |
| `predicted_actual.png` | Predicted against actual values for both models |
| `calibration.csv`, `calibration.png` | Mean observed against mean predicted values in 20 quantile bins |
| `lorenz.png` | How well each model ranks flows by value (Lorenz curves and normalised Gini) |
| `errors_year.csv`, `year_errors.png` | Held-out MSE of both models by trade year |
| `errors_distance_bin.csv`, `cell_errors.png` | Held-out MSE in cells of distance by exporter GDP |
| `pair_means.csv` | Mean observed and predicted values for each held-out country pair |
| **Model explanations** | |
| `importance.csv`, `block_importance.csv` | Permutation importance of each feature and of each feature block |
| `tree_gain.csv` | LightGBM split gain of each transformed feature |
| `glm_coefficients.csv` | GLM coefficients in original feature units |
| `pdp.csv`, `ice.csv`, `pdp.png` | Partial dependence of both models and individual conditional expectation curves (LightGBM). The remoteness panel shows LightGBM only, because the GLM uses country effects instead of remoteness |
| `dalex_pdp.csv` | Check of the partial dependence against an independent DALEX computation |
| `ale_distance.csv`, `ale_remoteness.csv`, `ale.png` | Accumulated local effects of distance and remoteness |
| `shap_beeswarm.png` | TreeSHAP contributions of LightGBM's leading features |
| `interactions.csv` | Pairwise interaction strength (Friedman's H²) of the core gravity inputs |
| **Robustness checks** | |
| `ladder.csv` | Scores as feature blocks are added one at a time, each fitted on the 40% tuning sample. The last row reuses the final model fitted on all training rows, so it changes the features and the training sample together and serves as a full-model reference |
| `additive.csv` | LightGBM refitted with one feature per tree |
| `monotonic.csv` | LightGBM with and without monotone constraints on GDP and distance |
| `sensitivity.csv` | Scores under a temporal split and a random row split, both with the primary hyperparameters held fixed |
| `ppml.csv` | Core Poisson (PPML) gravity model fitted in levels |
| **Run record** | |
| `run_manifest.json` | Code revision, configuration, prepared-data checksum and run time |

### Predict with a saved model

The held-out evaluation above is already done by `train`. This section shows how to reuse the saved models on new data whose trade is unknown, such as later years or a changed trade agreement, without training again. The saved pipelines take rows with the same columns and types as `data/gravity.parquet`. Pass new rows through `prediction_inputs` first: it checks that every required column is present, has the right type, has no infinite values and no missing GDP, distance, year or country code, and it keeps only the columns the model reads, so the target and other non-feature columns cannot reach the model. Run this from the project folder with `pixi run --locked python`:

```python
import joblib
import pandas as pd

from gravity_trade.paths import MODEL_RESULTS
from gravity_trade.preprocessing import prediction_inputs

# Your new exporter-importer-year rows, with the columns of data/gravity.parquet.
# Replace the placeholder with the absolute path of your own file.
new_rows = pd.read_parquet("/absolute/path/to/new_rows.parquet")
model = joblib.load(MODEL_RESULTS / "lgbm.joblib")
model.predict(prediction_inputs(new_rows, "LGBM"))  # log exports; use "GLM" for glm.joblib
```

## Tests, reproducibility and code checks

The automated tests check the code on small generated examples, so they need no data and take a few seconds:

```sh
pixi run --locked test
```

The random seed is fixed at 42 in `config.yaml`. It controls the country-pair split, the tuning sample, the cross-validation folds, the Optuna search and LightGBM, which also runs in deterministic mode. Rerunning `train` on the same machine therefore reproduces the same results.

The code checks look at the code itself: formatting, linting, type hints, notebook outputs and configuration files. They need no data and can be run at any time after installing the environment. They need a Git checkout: a clone of the repository, or an extracted folder that contains its `.git` directory. GitHub's **Download ZIP** leaves out the Git metadata, but you can still prepare the data, train the models and run the tests. In a Git checkout, run all checks with:

```sh
pixi run --locked lint
```

During development, the same checks ran automatically before every commit through a Git hook, installed with `pixi run --locked pre-commit install`. GitHub Actions (`.github/workflows/ci.yml`) also runs the tests and all code checks on every pull request and every push to `main`.

To record runs with MLflow, use the `tracking` environment. `pixi run --locked -e tracking track` logs the results already in `results/model_results/`, and `pixi run --locked -e tracking train-tracked` runs `train` first and then logs the new results.

## AI assistance

The AI tool used was Claude (Anthropic), through Claude Code. The uses were:

- AI helped draft function docstrings describing the inputs and return values, and suggested type annotations for function parameters and return values.
- AI helped review and debug the code, identify issues, and tidy the formatting. It also checked the placement of module-level constants and shared settings near the top of the Python files.
- I used AI to convert the report I wrote into LaTeX for typesetting and to generate the final PDF.
