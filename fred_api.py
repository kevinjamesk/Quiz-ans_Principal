from __future__ import annotations

import os
import logging
import warnings
from typing import List, Optional, Sequence

import pandas as pd
import requests

logger = logging.getLogger("fred_api")
logger.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
ch.setFormatter(formatter)
logger.addHandler(ch)

FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"


class FredAPIError(Exception):
    """Base class for errors in this module."""


def _ensure_api_key(api_key: Optional[str]) -> str:
    key = <fred=api-key> or os.environ.get("FRED_API_KEY")
    if not key:
        raise ValueError("FRED API key must be provided either via api_key parameter or FRED_API_KEY env var")
    return key


def _validate_dates_list(dates: Sequence) -> List[str]:
    if not isinstance(dates, (list, tuple, pd.Series)):
        raise TypeError("dates must be a list/tuple/Series of date-like strings or datetimes")
    parsed = []
    for d in dates:
        try:
            ts = pd.to_datetime(d)
        except Exception:
            raise ValueError(f"Could not parse date: {d}")
        parsed.append(ts.strftime("%Y-%m-%d"))
    return parsed


def get_fred_series(
    series_id: str,
    dates: Optional[Sequence] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: int = 10,
) -> pd.DataFrame:
    """
    Fetches a FRED series and returns a DataFrame with columns ['date','value'].

    Parameters
    - series_id: FRED series id string (e.g. 'DGS10', 'UNRATE')
    - dates: optional list/sequence of date-like values (strings or datetimes). If provided, only these
             dates will be returned (forward-filled where missing from previous values). If any requested
             date lies before the series inception an error is raised.
    - start_date, end_date: optional YYYY-MM-DD strings to limit the returned range. Ignored if `dates` set.
    - api_key: optional FRED API key (overrides FRED_API_KEY env var)

    Returns
    - pandas.DataFrame with columns ['date','value'], date column is datetime, value is float (NaN when missing)

    Raises
    - ConnectionError (requests problems)
    - ValueError (bad params, unknown series, all values missing, dates prior to inception)
    - TypeError (wrong input types)
    """
    if not isinstance(series_id, str):
        raise TypeError("series_id must be a string")

    key = _ensure_api_key(api_key)

    params = {
        "series_id": series_id,
        "api_key": key,
        "file_type": "json",
    }

    if dates is not None:
        parsed_dates = _validate_dates_list(dates)
        obs_start = min(parsed_dates)
        obs_end = max(parsed_dates)
        params["observation_start"] = obs_start
        params["observation_end"] = obs_end
    else:
        if start_date is not None:
            try:
                pd.to_datetime(start_date)
            except Exception:
                raise ValueError("start_date could not be parsed as a date")
            params["observation_start"] = start_date
        if end_date is not None:
            try:
                pd.to_datetime(end_date)
            except Exception:
                raise ValueError("end_date could not be parsed as a date")
            params["observation_end"] = end_date

    session = requests.Session()
    try:
        logger.info(f"Requesting FRED series {series_id} with params { {k:v for k,v in params.items() if k!='api_key'} }")
        r = session.get(FRED_BASE, params=params, timeout=timeout)
    except requests.exceptions.RequestException as exc:
        logger.exception("Connection to FRED failed")
        raise ConnectionError("Failed to connect to FRED API") from exc

    if r.status_code != 200:
        try:
            payload = r.json()
            msg = payload.get("error_message") or payload.get("message") or str(payload)
        except Exception:
            msg = r.text
        logger.error("FRED API request failed: %s", msg)
        raise ValueError(f"FRED API request failed with status {r.status_code}: {msg}")

    try:
        payload = r.json()
    except ValueError as exc:
        logger.exception("Invalid JSON from FRED")
        raise ValueError("Invalid JSON received from FRED API") from exc

    if "error_code" in payload or "error_message" in payload:
        msg = payload.get("error_message") or payload.get("message") or str(payload)
        logger.error("FRED returned error: %s", msg)
        raise ValueError(f"FRED API error: {msg}")

    observations = payload.get("observations")
    if observations is None:
        logger.error("No 'observations' key in FRED response: %s", payload)
        raise ValueError("Unexpected FRED response format: 'observations' missing")

    df = pd.DataFrame(observations)
    if df.empty:
        logger.error("FRED returned empty observations for series %s", series_id)
        raise ValueError(f"No data returned for series {series_id}")

    if "date" not in df.columns or "value" not in df.columns:
        logger.error("FRED returned unexpected columns: %s", df.columns.tolist())
        raise ValueError("FRED returned unexpected data columns")

    df = df[["date", "value"]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"].replace(".", pd.NA), errors="coerce")

    if df["value"].isna().all():
        logger.error("All values in returned FRED series are missing (None/NaN)")
        raise ValueError("All values returned by FRED are missing for series {series_id}")

    if dates is not None:
        req_dates = pd.to_datetime(parsed_dates)
        series_df = df.set_index("date").sort_index()

        first_series_date = series_df.index.min()
        if (req_dates.min() < first_series_date):
            msg = (
                f"Requested date {req_dates.min().date()} is prior to series inception {first_series_date.date()}"
            )
            logger.error(msg)
            raise ValueError(msg)

        req_index = pd.to_datetime(req_dates).normalize()
        req_df = pd.DataFrame(index=req_index)
        merged = req_df.join(series_df["value"]) 
        missing_before = merged["value"].isna()
        if missing_before.any():
            warnings.warn("Some requested dates were missing in the fetched data; forward-filling from previous available values")
            logger.warning("Forward-filling missing requested dates for series %s", series_id)
            merged["value"] = merged["value"].ffill()

        if merged["value"].isna().any():
            earliest_na = merged[merged["value"].isna()].index.min()
            msg = (
                f"Requested date {earliest_na.date()} has no prior data to forward-fill. Likely requested date is before series inception."
            )
            logger.error(msg)
            raise ValueError(msg)

        out = merged.reset_index().rename(columns={"index": "date"})
        out.insert(1, "value", out.pop("value"))
        out.columns = ["date", "value"]
        out["date"] = pd.to_datetime(out["date"]).normalize()
        return out

    df = df.sort_values("date").reset_index(drop=True)
    df = df[["date", "value"]]
    return df

#testing code 
#change XXXX to other series ids for testing
KEY = <fred-api>
if not KEY:
    print("No FRED_API_KEY set in environment. Set it to run live demonstrations/tests.")
else:
    from datetime import datetime, timedelta
    end = datetime.utcnow().date()
    start = end - timedelta(days=30)
    try:
        df_demo = get_fred_series("XXXX", start_date=start.isoformat(), end_date=end.isoformat(), api_key=KEY)
    except Exception as e:
        print("Demo failed:", e)