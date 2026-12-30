# Investor-sentiment-augmented gold futures forecasting

Python 3.12 | Version 2.6.0

## Install and test

&#x20;   python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v


## Quick start

&#x20;   python run.py --jobs 4


The default reads data/data.csv and runs all 16 specifications with a short smoke-test budget (one seed and two epochs). It contains 1,876 rows (19 history, 1,215 training, 242 validation, 400 test) and 24 predictors.

## Input

Place the authorized aligned daily CSV in private\_data/aligned.csv. The required fields are in data/aligned\_input\_template.csv. The original-study split is enforced for author\_data: 1,215 train, 242 validation, 400 test, preceded by at least 19 history rows. The date and close\_lag1 must correspond to the previous input trading day. Use public\_proxy for independently sourced alternative observations, not for the original study dataset. Retain data source records and date-availability metadata. The original spot-silver series may be supplied as silver\_spot\_usd through the release-input interface; the silver\_futures column is the compatibility name for that predictor.

## Run

Full parameter-grid analysis with the original training and repeat budgets:

&#x20;   python run.py --data private\_data/aligned.csv --data-kind author\_data --profile paper --search grid --jobs 4 --out runs/full


Run the manuscript's reported final hyperparameter settings:

&#x20;   python run.py --data private\_data/aligned.csv --data-kind author\_data --profile paper --search fixed --jobs 4 --out runs/fixed


The full search is computationally intensive. The fixed mode does not re-tune each specification and is a separate sensitivity run. For a short technical check use --profile smoke. The repository has not been executed with the original study inputs, which are not included.

## Source processing

&#x20;   python sentiment.py --posts private\_data/posts.csv --lexicon private\_data/lexicon.txt --out private\_data/daily\_sentiment.csv
    python align\_csv.py --market private\_data/market.csv --releases private\_data/releases.csv --sentiment private\_data/daily\_sentiment.csv --data-kind author\_data --out private\_data/aligned.csv


Use legally accessible source records and the authorized sentiment dictionary. Provide true information-availability dates rather than just period labels. Input templates are in data/. Optional --daily-sentiment private\_data/daily\_sentiment.csv uses the calendar-day series for descriptive plots. Without it the descriptive analysis is limited to aligned observations.

## Output

* all\_model\_results.csv, benchmark\_results.csv, ablation\_results.csv: MAE, RMSE, R², MAPE and run-level variation.
* all\_test\_predictions.csv, per\_run\_metrics.csv: test forecasts and metrics.
* selected\_features.csv, selected\_hyperparameters.csv, rfecv\_folds.csv, rfecv\_curve.csv: variable selection and tuning.
* sentiment\_descriptive.csv, sentiment\_correlation.csv and PNG figures.
* verification.json and protocol.json: metric recomputation, input hash and run settings.

Compare actual computed results against the published reference table:

&#x20;   python compare\_paper.py --results runs/full/all\_model\_results.csv --out runs/full/paper\_comparison.csv

