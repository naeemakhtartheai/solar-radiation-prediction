"""SolarCast model and data logic (no UI, unit-tested).

Findings that shape the model (see README):
- The station's weather columns carry almost no signal about radiation (R² ≈ 0 on held-out days),
  and UNIXTime was saved rounded to 4 distinct values, so neither is used.
- The sun's elevation angle, time of day and day of year explain most of the variation
  (R² ≈ 0.8 on held-out weeks). Predictions are averaged over the surrounding ±7 days so
  the model learns the seasonal pattern instead of memorising individual days.
The models are small and train in about a second at start-up, so no pickle files (and no
scikit-learn version pins) are needed.
"""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "model-training", "dataset", "mardan.csv")
WEATHER = ["Temperature", "Pressure", "Humidity", "WindDirection(Degrees)", "Speed"]
FEATURES = ["elevation", "hour", "doy_sin", "doy_cos"]
TIME_SEASON = ["hour", "doy_sin", "doy_cos"]
DAYLIGHT = 50  # radiation above this counts as useful daylight
LAT, LON, UTC_OFFSET = 34.20, 72.05, 5.0  # Mardan, Pakistan (PKT)
SEASON_DAYS = 7  # average predictions over ±7 days


def sun_elevation(t: pd.Series) -> np.ndarray:
    """Solar elevation angle in degrees (NOAA approximation) for local times in Mardan."""
    doy = t.dt.day_of_year.to_numpy()
    hr = (t.dt.hour + t.dt.minute / 60).to_numpy()
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.radians((hr * 60 + eqt + 4 * LON - 60 * UTC_OFFSET) / 4 - 180)
    lat = np.radians(LAT)
    cz = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)
    return np.degrees(np.arcsin(np.clip(cz, -1, 1)))


def load_data(path=DATA) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["time"] = pd.to_datetime(d["Data"], format="%m/%d/%Y %H:%M")
    d = d.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    return add_features(d)


def add_features(d: pd.DataFrame, col="time") -> pd.DataFrame:
    t = d[col]
    d = d.copy()
    d["hour"] = t.dt.hour + t.dt.minute / 60
    doy = t.dt.day_of_year
    d["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    d["elevation"] = sun_elevation(t)
    return d


def _gb(**kw):
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0, **kw)


@dataclass
class SolarModel:
    mid: HistGradientBoostingRegressor
    low: HistGradientBoostingRegressor
    high: HistGradientBoostingRegressor

    @classmethod
    def fit(cls, d: pd.DataFrame):
        X, y = d[FEATURES], d["Radiation"]
        return cls(_gb().fit(X, y), _gb(loss="quantile", quantile=0.05).fit(X, y),
                   _gb(loss="quantile", quantile=0.95).fit(X, y))

    def predict(self, times) -> pd.DataFrame:
        t = pd.Series(pd.to_datetime(pd.Series(times))).reset_index(drop=True)
        out = {k: np.zeros(len(t)) for k in ("radiation", "low", "high")}
        for off in range(-SEASON_DAYS, SEASON_DAYS + 1):
            X = add_features(pd.DataFrame({"time": t + pd.Timedelta(days=off)}))[FEATURES]
            out["radiation"] += self.mid.predict(X)
            out["low"] += self.low.predict(X)
            out["high"] += self.high.predict(X)
        n = 2 * SEASON_DAYS + 1
        mid = (out["radiation"] / n).clip(0)
        low = np.minimum((out["low"] / n).clip(0), mid)
        high = np.maximum((out["high"] / n).clip(0), mid)
        return pd.DataFrame({"time": t, "radiation": mid, "low": low, "high": high})

    def day(self, date, step_min=15) -> pd.DataFrame:
        start = pd.Timestamp(date).normalize()
        c = self.predict(pd.date_range(start, start + pd.Timedelta(hours=24), freq=f"{step_min}min", inclusive="left"))
        win = max(1, round(60 / step_min))  # smooth over about an hour
        for k in ("radiation", "low", "high"):
            c[k] = c[k].rolling(win, center=True, min_periods=1).mean()
        c["low"], c["high"] = np.minimum(c["low"], c["radiation"]), np.maximum(c["high"], c["radiation"])
        return c

    def at(self, when) -> pd.Series:
        """Prediction at one time, read from the smoothed day curve."""
        when = pd.Timestamp(when)
        c = self.day(when.date())
        return c.iloc[int((c["time"] - when).abs().idxmin())]


def day_summary(curve: pd.DataFrame) -> dict:
    lit = curve[curve["radiation"] > DAYLIGHT]
    peak = curve.loc[curve["radiation"].idxmax()]
    step_h = (curve["time"].iloc[1] - curve["time"].iloc[0]) / pd.Timedelta(hours=1)
    return {
        "peak": float(peak["radiation"]), "peak_time": peak["time"],
        "daylight_hours": round(len(lit) * step_h, 1),
        "first": lit["time"].min() if len(lit) else None, "last": lit["time"].max() if len(lit) else None,
        "daily_total": float(curve["radiation"].sum() * step_h),  # radiation-hours
    }


def best_window(curve: pd.DataFrame, hours=3) -> tuple:
    """Start and end of the consecutive window with the most radiation."""
    step_h = (curve["time"].iloc[1] - curve["time"].iloc[0]) / pd.Timedelta(hours=1)
    n = max(1, int(round(hours / step_h)))
    roll = curve["radiation"].rolling(n).sum()
    end = int(roll.idxmax())
    return curve["time"].iloc[end - n + 1], curve["time"].iloc[end] + pd.Timedelta(hours=step_h)


def evaluate(d: pd.DataFrame) -> dict:
    """Hold out whole weeks (every 5th week, all seasons) and every 5th day; compare inputs."""
    weeks = ((d["time"] - d["time"].min()).dt.days // 7).to_numpy()
    days = d["time"].dt.normalize().rank(method="dense").to_numpy()
    out = {}
    for name, test in [("weeks", weeks % 5 == 2), ("days", days % 5 == 0)]:
        tr, te = d[~test], d[test]
        y = te["Radiation"].to_numpy()

        def score(p):
            return {"mae": round(float(mean_absolute_error(y, p)), 1), "r2": round(float(r2_score(y, p)), 3)}

        def plain(cols):
            return score(_gb().fit(tr[cols], tr["Radiation"]).predict(te[cols]).clip(0))

        m = SolarModel.fit(tr).predict(te["time"])
        out[name] = {
            "test_rows": int(test.sum()), "test_days": int(len(set(te["time"].dt.date))),
            "baseline": score(np.full(len(te), tr["Radiation"].mean())),
            "weather_only": plain(WEATHER),
            "time_season": plain(TIME_SEASON),
            "time_season_weather": plain(TIME_SEASON + WEATHER),
            "solarcast": score(m["radiation"].to_numpy()),
            "range_coverage": round(float(((y >= m["low"].to_numpy()) & (y <= m["high"].to_numpy())).mean()), 3),
        }
    return out
