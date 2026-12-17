# ☀️ SolarCast: Solar Radiation Prediction for Mardan

**When will the sun deliver?** SolarCast predicts solar radiation in Mardan, Pakistan for any date and time of day. It draws the whole day's curve with a likely range, finds the best hours for solar power, and maps the entire year. It learned from a year of weather-station readings (June 2023 – June 2024).

![SolarCast](docs/screenshot.png)

## What you get

- **Any date, any time:** the predicted radiation, its likely range, the day's peak, hours of useful sunlight and how strong the day is compared with the best day of the year.
- **Best window:** the 1–6 hours with the most sun, e.g. for scheduling solar charging, drying or pumping.
- **Day curve** with a shaded likely range. Dates inside the station data also show the real measured readings.
- **Year at a glance:** a day × hour heatmap and the average daily total for each month.
- **Compare dates** side by side, for example the summer and winter solstice.
- **Model & findings:** how it works, how it was tested and what the data revealed, inside the app.
- **CSV export** of any day's predictions.

## Try it in one step

**Windows:** double-click `run.bat`. **macOS / Linux:** `./run.sh`. Both need Python 3.10 or newer (tested on 3.12 and 3.13).

Or by hand:

```bash
git clone https://github.com/naeemakhtartheai/solar-radiation-prediction.git
cd solar-radiation-prediction
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The model trains on the station data at start-up (about 2 seconds), so there are no stored model files that could break on another library version.

## How it works

```mermaid
flowchart LR
    D[(mardan.csv<br/>8,806 readings)] --> F[Features: sun elevation angle,<br/>time of day, day of year]
    F --> G[Gradient-boosted trees<br/>median + 5th/95th percentiles]
    G --> S[Average over ±7 days<br/>and smooth within the day]
    S --> UI[Streamlit app]
```

- **Sun elevation** is computed for Mardan (34.2° N, 72.05° E, PKT) from the date and time with the NOAA solar-position approximation.
- **Gradient-boosted trees** (scikit-learn `HistGradientBoostingRegressor`) predict radiation. Two quantile models give the likely range.
- **Seasonal averaging:** each prediction is the mean over the surrounding ±7 days, so the model follows the season instead of memorising single days. This makes the curves about 5× smoother with the same accuracy.

## How well it works

Every 5th **week** (73 days, spread over the year) was held out from training. Results are in [`docs/metrics.json`](docs/metrics.json); re-run them with `python evaluate.py`.

| Inputs | Average error (held-out weeks) | R² |
|---|---|---|
| Always guess the average | 299.7 | ≈ 0 |
| Weather columns only | 308.0 | −0.17 |
| Time + season + weather columns | 93.0 | 0.77 |
| **SolarCast** (sun angle + time + season, smoothed) | **85.7** | **0.79** |

About 62% of held-out readings fall inside the likely range. Holding out single days instead of weeks gives an error of 60.0 (R² 0.83).

![Model and findings](docs/model.png)

### What the data revealed

- **The weather columns carry no usable signal.** Temperature, pressure, humidity and wind predict radiation no better than guessing the average, and adding them makes results worse. Their values also don't follow the day: temperature barely changes between night and noon, and "Pressure" ranges 0–10 while "Speed" sits around 95–98. They most likely don't line up with the timestamps or are mislabelled.
- **`UNIXTime` was saved rounded** to 4 distinct values (e.g. `1.69E+09`), so it can't be used as a time feature.
- The **original version** of this project used Linear Regression on those columns, plus a pickled Prophet model. Both were broken: the regression returned about 10¹¹ for every input because of the rounded `UNIXTime`, and the Prophet pickle can't be loaded with pandas 2 or later. SolarCast replaces both. The demo video `solarRadiation_prediction.mp4` shows that original version.

## Project layout

```
app.py                      Streamlit UI
core.py                     features, sun position, model, evaluation (no UI)
evaluate.py                 re-runs the held-out test, writes docs/metrics.json
model-training/             original notebook and the station dataset
tests/                      pytest suite, including a headless run of the whole app
```

Run the tests with `pip install pytest && pytest -q`.

## Limitations

- It predicts the **typical** radiation for a date and time. It can't see clouds, dust or rain on a specific day, so it is an expected value, not a weather forecast.
- One station and one year of data.
- The station's yearly pattern is unusual (winter months come out about as strong as June, and some days dip at midday), so check the source data's quality before relying on absolute values.
- Units are as recorded by the station, most likely W/m².

## Tech

Python · scikit-learn · pandas · NumPy · Plotly · Streamlit

## License

MIT
