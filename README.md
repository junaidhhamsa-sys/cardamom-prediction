# Cardamom Yield and Price Prediction

A Streamlit app that explores Indian cardamom data and predicts yield and auction price with scikit-learn models.

## Pages

| Page | What it shows |
|---|---|
| Dashboard | Record counts, averages and yearly trends |
| Data Analysis | Summary tables, distributions, correlations and trends |
| Yield Prediction | Predicted yield from state, season, area, rainfall, fertilizer and pesticide |
| Price Prediction | Predicted average auction price from the three previous auctions |
| Model Performance | Test scores and actual-versus-predicted charts |

## Data

- **Yield:** 74 records, 1997 to 2019, from five Indian states.
- **Price:** 2,836 small cardamom auctions, November 2014 to April 2021.

## Models and results

| Target | Model | MAE | RMSE | R² |
|---|---|---|---|---|
| Yield | Random Forest | 0.234 | 0.680 | 0.030 |
| Price (₹/Kg) | Linear Regression | 55.58 | 79.05 | 0.992 |
| Price baseline: repeat previous price | none | 57.40 | 79.35 | 0.992 |

The yield model was tested on a random 20% of the records, and the price model on the latest 20% of auctions.

## Limitations

- **The yield model is not reliable.** An R² of 0.03 means it explains almost none of the variation in yield. The dataset is very small.
- **The price model is only slightly better than repeating the previous price.** Its high R² comes mostly from prices changing little between auctions.
- The price data ends in April 2021, so predictions for later dates are less reliable.

This is a learning project. Do not use it for farming or trading decisions.

## Run it

Developed with Python 3.13.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

## Project layout

- `app.py`: the Streamlit app
- `data/`: the yield and price datasets
- `models/`: the saved models
- `notebook/`: data analysis and model training
