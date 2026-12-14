"""Holiday-aware TrackedRegimeHBD (PLAN.md, Dec 12-13).

The simulator's occupants never come in on US federal holidays (`conversion_utils.is_work_day`: weekday and not in
`holidays.US()`), but the observations carry only time of day and day of week, so HBD pre-conditions the building
for a holiday morning nobody arrives to. Knowing the calendar date, a holiday is treated like a weekend day: no
comfort period, and the start lead aims at the next real work day.

The date: the weather is replayed from the kit's real 2023 hourly station files, interpolated at the simulator's own
clock, and the outside-air sensor reports it exactly. After `MATCH_HOURS` of readings the trace is matched against
every 5-minute start offset of every station; a clear match gives the date (from 12 h on, the closest two of the
312 Sunday-06:00 candidates differ by 0.29 K RMS, the true one by 0.000 K). No clear match: plain TrackedRegimeHBD.

`start_date` (the local date of the first step) can also be set from outside, for the ceiling run.
"""
from __future__ import annotations

import base64
import datetime
import zlib

import numpy as np

from sbx.analytical.controller.hbd_tracked import TrackedRegimeHBD

# US federal holidays as the simulator's `holidays.US()` lists them (observed dates included), 2023-2024.
US_HOLIDAYS = frozenset(datetime.date.fromisoformat(d) for d in (
    "2023-01-01", "2023-01-02", "2023-01-16", "2023-02-20", "2023-05-29", "2023-06-19", "2023-07-04", "2023-09-04",
    "2023-10-09", "2023-11-10", "2023-11-11", "2023-11-23", "2023-12-25",
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02", "2024-10-14",
    "2024-11-11", "2024-11-28", "2024-12-25"))

WEATHER_YEAR_START = datetime.datetime(2023, 1, 1)
WEATHER_B64 = None        # the submission build embeds the hourly series here; sbx reads the kit's CSV files
MATCH_HOURS = 12.0        # first attempt; retried every hour up to MATCH_LAST_HOURS
MATCH_LAST_HOURS = 30.0
MATCH_OK_K = 0.05         # RMS of the best match
MATCH_GAP_K = 0.25        # RMS of the best other candidate (more than 2 h away, or another station)


def is_work_day(date: datetime.date) -> bool:
    return date.weekday() < 5 and date not in US_HOLIDAYS


def _weather() -> dict:
    """Hourly outside temperature (°C) per station, 2023-01-01 00:00 onward."""
    if WEATHER_B64 is not None:
        raw = np.frombuffer(zlib.decompress(base64.b64decode(WEATHER_B64)), dtype=np.int16)
        names = ("atlanta", "denver", "fairbanks", "minneapolis", "phoenix", "singapore")
        return {n: s.astype(float) / 10.0 for n, s in zip(names, raw.reshape(len(names), -1))}
    import pandas as pd
    from sbx import paths
    out = {}
    for f in sorted((paths.KIT / "smart_buildings" / "weather" / "csv").glob("*.csv")):
        df = pd.read_csv(f)
        out[f.stem] = df["TempC"].to_numpy(float)
    return out


def match_start(temps_c: np.ndarray, weather: dict):
    """Best (station, start datetime) for a 5-minute trace starting at the episode's first step, or None."""
    n = len(temps_c)
    best = []                                        # (rms, station, offset in 5-min steps)
    for name, hourly in weather.items():
        fine = np.interp(np.arange(0, (len(hourly) - 1) * 12 + 1) / 12.0, np.arange(len(hourly)), hourly)
        if len(fine) < n:
            continue
        # sliding sum of squared differences via cumulative sums and a correlation
        c1 = np.concatenate([[0.0], np.cumsum(fine)])
        c2 = np.concatenate([[0.0], np.cumsum(fine * fine)])
        m = len(fine) - n + 1
        cross = np.correlate(fine, temps_c, mode="valid")
        sse = (c2[n:n + m] - c2[:m]) - 2.0 * cross + float(np.dot(temps_c, temps_c))
        rms = np.sqrt(np.maximum(sse, 0.0) / n)
        order = np.argsort(rms)[:50]
        best.extend((float(rms[i]), name, int(i)) for i in order)
    if not best:
        return None
    best.sort()
    rms0, name0, off0 = best[0]
    rivals = [r for r, nm, off in best[1:] if nm != name0 or abs(off - off0) > 24]
    if rms0 > MATCH_OK_K or (rivals and rivals[0] < MATCH_GAP_K):
        return None
    return name0, WEATHER_YEAR_START + datetime.timedelta(minutes=5 * off0)


class HolidayTrackedHBD(TrackedRegimeHBD):
    start_date: datetime.date | None = None

    def __init__(self, meta, spec, params=None):
        names = list(meta["observation_field_names"])
        outside = [i for i, f in enumerate(names) if f.endswith("outside_air_temperature_sensor")]
        self.date_outside_col = outside[0] if outside else None
        super().__init__(meta, spec, params)

    def reset(self):
        super().reset()
        self.today = self.start_date
        self.last_clock_hour = None
        self.outside_trace = []
        self.date_found = None                   # (station, start datetime) once matched
        self.forecast = None                     # the matched station's 5-minute outside temperature (K)
        self.forecast_index = None               # its index at the latest observation
        self.plain_ema = None                    # the parent's 24 h outside average, kept without the forecast
        self.next_match = MATCH_HOURS

    # ---------------------------------------------------------------- date
    def _find_date(self, obs):
        if self.today is not None or self.date_outside_col is None or self.next_match is None:
            return
        value = float(obs[self.date_outside_col])
        if not np.isfinite(value):
            self.next_match = None
            return
        self.outside_trace.append(value - 273.15 if value > 150.0 else value)
        hours = (len(self.outside_trace) - 1) / 12.0
        if hours < self.next_match:
            return
        self.next_match = self.next_match + 1.0 if hours < MATCH_LAST_HOURS else None
        found = match_start(np.asarray(self.outside_trace), _weather_cached())
        if found is None:
            return
        station, start = found
        now = start + datetime.timedelta(minutes=5 * (len(self.outside_trace) - 1))
        hour, day = TrackedRegimeHBD._clock(self, obs)
        # the match must agree with the observed clock and weekday
        if abs(((now.hour + now.minute / 60.0) - hour + 12.0) % 24.0 - 12.0) > 0.2:
            self.next_match = None
            return
        if day is not None and now.weekday() != day:
            self.next_match = None
            return
        self.date_found = (station, start)
        hourly = _weather_cached()[station]
        self.forecast = 273.15 + np.interp(np.arange(0, (len(hourly) - 1) * 12 + 1) / 12.0, np.arange(len(hourly)), hourly)
        self.forecast_index = int(round((start - WEATHER_YEAR_START).total_seconds() / 300.0)) + len(self.outside_trace) - 1
        self.today = now.date()
        self.last_clock_hour = hour
        self.next_match = None

    def _sense(self, obs):
        super()._sense(obs)
        try:
            self._find_date(np.asarray(obs, dtype=float).reshape(-1))
        except Exception:
            self.next_match = None

    def _decide(self, obs):
        # With the date known, the regime follows the true outside temperature averaged over the past and the next
        # `forecast_regime_h` / 2 hours instead of a 24 h moving average that lags a cold snap (PLAN.md Dec 13). The
        # parent's EMA update is pre-set so that it lands exactly on that mean.
        span = self.tracker_cfg.get("forecast_regime_h")
        if span and self.forecast is not None and self.outside_ema is not None:
            i = self.forecast_index + 1
            half = int(round(float(span) * 6.0))
            window = self.forecast[max(0, i - half):i + half + 1]
            arr = np.asarray(obs, dtype=float).reshape(-1)
            temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
            temps = [t for t in temps if np.isfinite(t)]
            if len(window) and temps:
                now = float(np.mean(temps))
                target = float(np.mean(window))
                if self.tracker_cfg.get("forecast_regime_cold_only"):
                    # enter cold on the forecast, leave it only when the plain lagging average agrees
                    target = min(target, self.plain_ema + self.alpha * (now - self.plain_ema))
                self.outside_ema = (target - self.alpha * now) / (1.0 - self.alpha)
        if self.forecast_index is not None:
            self.forecast_index += 1
        saved = self.outside_ema
        result = super()._decide(obs)
        # the plain 24 h average the parent would have kept, for the cold-only mode
        arr = np.asarray(obs, dtype=float).reshape(-1)
        temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
        temps = [t for t in temps if np.isfinite(t)]
        if temps:
            now = float(np.mean(temps))
            self.plain_ema = now if self.plain_ema is None else self.plain_ema + self.alpha * (now - self.plain_ema)
        del saved
        return result

    # -------------------------------------------------------------- calendar
    def _clock(self, obs):
        hour, day = super()._clock(obs)
        if self.today is not None:
            if self.last_clock_hour is not None and hour < self.last_clock_hour - 12.0:   # local midnight passed
                self.today = self.today + datetime.timedelta(days=1)
            self.last_clock_hour = hour
        return hour, day

    def _hours_to_start(self, hour, day):
        if self.today is None:
            return super()._hours_to_start(hour, day)
        for ahead in range(10):
            date = self.today + datetime.timedelta(days=ahead)
            if is_work_day(date):
                wait = ahead * 24.0 + self.day_start - hour
                if wait > 0.0:
                    # After a long break (3+ idle days, i.e. a holiday weekend) the building mass has drifted further
                    # than after a weekend: start the recovery earlier (PLAN.md Dec 13).
                    extra = float(self.tracker_cfg.get("holiday_lead_h", 0.0))
                    if extra > 0.0:
                        idle = 0
                        while idle < 7 and not is_work_day(date - datetime.timedelta(days=idle + 1)):
                            idle += 1
                        if idle >= 3:
                            wait = max(wait - extra, 1e-3)
                    return wait
        return 99.0

    def _targets(self, obs, estimate, hour, day):
        if self.today is None or is_work_day(self.today):
            return super()._targets(obs, estimate, hour, day)
        # A holiday: no comfort period today (the weekend path), whatever the schedule flag says.
        now_col, day_end = self.now_col, self.day_end
        self.now_col, self.day_end = None, self.day_start
        try:
            return super()._targets(obs, estimate, hour, day)
        finally:
            self.now_col, self.day_end = now_col, day_end


_WEATHER = None


def _weather_cached():
    global _WEATHER
    if _WEATHER is None:
        _WEATHER = _weather()
    return _WEATHER
