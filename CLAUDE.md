# NBA Shot Intelligence Model

Predicts NBA field goal probability (shot quality) and compares it to actual results (shot making). Ends in a coach-facing Streamlit dashboard.

## Stack
- Python 3.13, pandas, scikit-learn, nba_api, pyarrow, matplotlib, Streamlit
- Windows + PowerShell, venv in .venv

## Layout
- src/: data pipeline, features, models
- data/raw/: cached shot logs as parquet (gitignored)
- notebooks/: exploration
- app/: Streamlit dashboard

## Rules
- Cache every nba_api pull to data/raw/ and never re-download a cached season
- Sleep between API calls; nba_api rate-limits
- Split train/test by season, never randomly
- Evaluate with log loss, AUC, and calibration, not just accuracy
- Keep code simple and explain changes briefly