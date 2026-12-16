# Solar Radiation Prediction & Forecasting

A Flask web app that **predicts solar radiation** from weather readings and **forecasts radiation trends** for a chosen date range. Models were trained on weather-station data from Mardan, Pakistan (June 2023 onward).

▶️ Demo video: [`solarRadiation_prediction.mp4`](solarRadiation_prediction.mp4)

## How it works

```mermaid
flowchart LR
    D[(mardan.csv<br/>~8.8k readings)] --> N[training.ipynb]
    N --> LR[Linear Regression<br/>newmodel.pkl]
    N --> PR[Prophet<br/>prophet_model.pkl]
    UI[HTML form] -- POST /predict JSON --> LR
    UI -- POST /forecast dates --> PR
    PR --> G[Trend and seasonality<br/>component plots]
```

- **Prediction** (`/predict`): Linear Regression on UNIX time, temperature, pressure, humidity, wind direction, and wind speed.
- **Forecast** (`/forecast`): a Prophet model of radiation over time, plotted as trend and seasonality components for the dates you pick.

## Model comparison (from `model-training/training.ipynb`)

| Model | MAE | RMSE |
|---|---|---|
| Linear Regression (shipped) | 271.8 | 335.6 |
| Ridge (CV) | 271.9 | 335.7 |
| SGD Regressor | 271.5 | 335.6 |
| AdaBoost | 327.3 | 360.4 |
| XGBoost | 264.4 | 324.9 |

Errors are in the dataset's radiation units. The linear models perform about the same, and XGBoost is slightly better.

## Setup

Python 3.9–3.11.

```bash
git clone https://github.com/naeemakhtartheai/solar-radiation-prediction.git
cd solar-radiation-prediction
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                                      # http://127.0.0.1:5000
```

The prediction model was saved with scikit-learn 1.3.2, which is pinned.

## API

`POST /predict`

```json
{
  "UNIXTime": 1688255700,
  "Temperature": 31.5,
  "Pressure": 1008.2,
  "Humidity": 44,
  "WindDirection(Degrees)": 180,
  "Speed": 3.2
}
```

```json
{ "prediction": 512.3 }
```

`POST /forecast` (form fields `start_date`, `end_date` as `YYYY-MM-DD`) returns a page with the forecast plots.

## Limitations

- Errors are large relative to typical radiation values; a linear model can't capture the day/night cycle well. Time-of-day features or a gradient-boosted model would help.
- The forecast covers at most about 5 years after the training data.
- The notebook reads the CSV from a local Windows path; change it to `dataset/mardan.csv` to rerun.

## License

MIT
