# CS549 Traffic Forecasting Project Group 9

This repository contains our final project implementation for the CS549 Traffic Forecasting Challenge using the METR-LA dataset.

The project compares Linear Regression, Historical Average, GRU, TCN, and DCRNN models. The task uses the previous 12 traffic speed measurements, corresponding to 60 minutes, to predict the following 12 measurements, or the next 60 minutes.

## Setup

Clone the repository and move into the project directory.

```bash
git clone https://github.com/carloszamora08/CS549-Traffic-Forecast-Project.git
cd CS549-Traffic-Forecast-Project
```

A local Python environment can optionally be created and activated before running the project.

Install the required libraries with:

```bash
pip install -r requirements.txt
```

Unless otherwise stated, all commands should be run from the root directory of the repository.

## Preprocessing

Before running the models, generate the preprocessed data with:

```bash
python -m preprocessing.save_processed_data
```

This runs our preprocessing pipeline and creates the processed training, validation, and test files under:

```text
data/preprocessed/
```

## Models

Each model has its own code and can be run independently. We use separate files instead of running every model from a single script because some models, especially the DCRNN, take significantly longer to train.

### Linear Regression

Run the Linear Regression baseline with:

```bash
python -m models.baselines.linear_regression_baseline --ridge <alpha>
```

The script trains the model, evaluates it on the validation data, and saves its validation predictions and MAE results.

### Historical Average

Run the Historical Average baseline with:

```bash
python -m models.baselines.historical_average_baseline
```

The script creates the Historical Average model from the training data and saves its validation predictions and MAE results.

### GRU

The GRU model is defined in:

```text
models/gru/gru_seq2seq.py
```

This file does not need to be run directly.

Train the GRU with:

```bash
python models/gru/train_gru.py
```

This trains the model and saves the best checkpoint found during validation.

After training, evaluate the saved model with:

```bash
python models/gru/evaluate_gru.py
```

This generates the GRU validation predictions and MAE results used in the final comparison.

### TCN

Run the experimental TCN model with:

```bash
python models/tcn/train_tcn_custom.py
```

This trains and validates the TCN model and saves its results.

### DCRNN

The final DCRNN model is implemented as a Jupyter Notebook under:

```text
models/dcrnn/
```

Start Jupyter with:

```bash
jupyter notebook
```

Then open the DCRNN notebook and run its cells in order.

The notebook contains the construction of the sensor graph, model definition, training, validation, and final test prediction generation. The final cells load/use the trained DCRNN model on the test split and create the submission file used for the leaderboard.

CUDA is used when available. The DCRNN takes significantly longer to train than the other models and took approximately five hours on the hardware used for our final experiment.

## Evaluation and Visualization

After the models have generated their validation result files, run the final evaluation with:

```bash
python -m evaluation.evaluate_all
```

This script compares the models using the available validation results and calculates:

- Overall MAE, RMSE, and MAPE
- MAE across the 12 forecasting horizons
- MAE by time of day
- MAE by traffic state and day type
- MAE by sensor

The script also includes Persistence as an additional reference baseline.

The DCRNN and TCN only saved their horizon-wise MAE files, so they are included in the overall MAE and forecasting-horizon comparisons, but not in analyses that require their complete validation prediction tensors.

The same script generates the figures used for the experimental analysis. The generated CSV and image files are saved under:

```text
evaluation/results/
```

## Reproducing the Project

The general order for reproducing the project is:

1. Install the requirements.
2. Run the preprocessing pipeline.
3. Train the desired model or models.
4. Run any model-specific evaluation needed to generate its saved results.
5. Run `python -m evaluation.evaluate_all` to generate the final comparisons and visualizations.

The models are kept as separate implementations so that they can be trained and evaluated independently without requiring every model to be retrained each time.