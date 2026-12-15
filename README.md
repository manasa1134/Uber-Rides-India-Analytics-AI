# Uber Rides India – Data Analytics & Demand Forecasting

A Streamlit dashboard using **`uber_rides_india_v2.csv`** as its only source dataset. The existing dashboard structure has been retained and connected to the v2 file; the older `uber_rides_india.csv` is not required in this project folder.

## Dashboard sections
1. Executive summary and business KPIs
2. Project and data-quality overview
3. Ride status and operational analysis
4. Revenue and ride-type analysis
5. Time, demand and payment analysis
6. Customer, driver and surge analysis
7. Random Forest seven-day demand forecast and model evaluation
8. Business insights and optional saved Gemini analysis
9. Recommendations and data exports

## Project structure

```text
Uber_Rides_India_Analytics/
├── app.py
├── uber_rides_india_v2.csv
├── requirements.txt
├── README.md
└── AI_Features/
    ├── demand_forecasting.py
    ├── demand_insights.py
    ├── gemini_insights.py
    └── outputs/
        ├── demand_forecast_next_7_days.csv
        ├── model_evaluation.csv
        └── demand_business_insights.txt
```

## Run locally (Windows PowerShell)

Open PowerShell in this folder and run:

```powershell
python -m pip install -r requirements.txt
python AI_Features/demand_forecasting.py
python AI_Features/demand_insights.py
streamlit run app.py
```

The browser dashboard will open at the local Streamlit address printed in the terminal.

## Optional Gemini report

The dashboard works without a Gemini API key. To generate an optional AI-written commentary report, create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_valid_api_key
GEMINI_MODEL=gemini-2.5-flash
```

Then run:

```powershell
python AI_Features/gemini_insights.py
```

Gemini is optional; no live API call is made every time the dashboard opens. A valid API key and model access are required.

## Data quality and metric definitions

- Source CSV: `uber_rides_india_v2.csv` (100,000 rows, 20 columns).
- Three pickup timestamps fail the supplied `%d-%m-%Y %H:%M` format and are excluded.
- Dashboard analysis is restricted to valid 2024 records (99,997 rows before any dashboard filters).
- Missing values are not replaced with invented values. Fare revenue and commission are shown separately.
- The dataset does not contain a complete cost structure, so the dashboard does not calculate or claim profit.
- Completed-ride fare revenue is the sum of `fare_amount` for rows whose status is `Completed`.

## Forecast methodology

Completed rides are grouped by city and day. A Random Forest Regressor uses calendar features, lagged ride counts (1, 7, 14 and 28 days), and a prior seven-day rolling average. The final 30 feature-ready historical days are held out for evaluation using MAE and RMSE. The model is then trained on all available 2024 daily history and predicts the seven dates immediately following the historical period. These are historical-data-based forecast dates, not a live forecast from today's date.

## Live dashboard

Open the deployed Streamlit application:

**[Uber Rides India Analytics – Live Dashboard](https://uber-rides-india-analytics-ai-hinwv8eqqiax4vqqvczbvx.streamlit.app/)**

GitHub repository: https://github.com/manasa1134/Uber-Rides-India-Analytics-AI
