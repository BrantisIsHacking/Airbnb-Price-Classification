# Airbnb Listing Price Classification

This project predicts whether a New York City Airbnb listing belongs to the high-price segment. The analysis compares an interpretable logistic regression model with a feedforward neural network.

## Project Files

- `airbnb_price_classification.ipynb`: End-to-end analysis, preprocessing, modeling, evaluation, and conclusions.
- `airbnbListingsData.csv`: Airbnb listing data used for the analysis.
- `censusData.csv`: Census data included with the project. The notebook currently defines its file path but does not use it in the modeling workflow.

## Workflow

The notebook covers:

1. Loading and exploring the Airbnb data.
2. Reviewing class balance, missing values, feature relationships, and correlations.
3. Converting `price_category` into a binary label (`high` = 1, `low` = 0).
4. Imputing missing numeric values with medians and categorical values with the most frequent category.
5. One-hot encoding categorical features.
6. Training and tuning logistic regression with five-fold cross-validation using F1 scoring.
7. Training a two-layer neural network with standardized inputs.
8. Comparing accuracy, F1 score, interpretability, and training cost.

## Results

The recorded held-out test results are:

| Model | Accuracy | F1 Score |
| --- | ---: | ---: |
| Logistic Regression | 0.8055 | 0.5378 |
| Neural Network | 0.8276 | 0.6133 |

Grid search selected `C=10` for logistic regression, with a best cross-validation F1 score of `0.5453`.

The neural network performed better on both reported metrics, but required 63.33 seconds to train and showed mild overfitting after approximately 60 epochs. Logistic regression remains easier to explain and maintain, so the notebook recommends further tuning it before deployment, including class weighting and threshold tuning.

## Running the Notebook

1. Open `airbnb_price_classification.ipynb` in VS Code or Jupyter.
2. Select a Python 3 environment with the required packages installed.
3. Run the cells from top to bottom.

The notebook expects both CSV files to be in the same directory as `airbnb_price_classification.ipynb`.

## Limitations and Future Work

The data is observational and unevenly distributed across neighbourhoods and listing types. Future work should evaluate performance by neighbourhood and room type, test class-weighted models, tune the prediction threshold, and monitor prediction drift on future listings.
