import datetime as dt

import numpy as np
import pandas as pd
import pytest

from goldlab.data import dukascopy as dk
from goldlab.data.quality import cross_check_daily, quality_report
from goldlab.data.resample import load_timeframe, resample_bars, to_server_time
from goldlab.data.synthetic import generate_m1, is_synthetic


def _m1(day, n=5, start_min=600, price=1500.0, vol=1.0):
    idx = pd.Timestamp(day, tz="UTC") + pd.to_timedelta(start_min + np.arange(n), unit="min")
    p = price + np.arange(n) * 0.5
    return pd.DataFrame({"open": p, "high": p + 0.3, "low": p - 0.2, "close": p + 0.1,
                         "volume": np.full(n, vol)}, index=pd.DatetimeIndex(idx, name="time"))


def test_bi5_roundtrip():
    day = dt.date(2021, 3, 4)
    df = _m1(day)
    blob = dk.encode_candles(df, day, 1000.0)
    back = dk.decode_candles(blob, day, 1000.0)
    pd.testing.assert_frame_equal(back, df, check_freq=False, check_index_type=False, atol=1e-9)


def test_url_uses_zero_based_month():
    assert dk.day_url("XAUUSD", dt.date(2016, 1, 4), "BID").endswith("/XAUUSD/2016/00/04/BID_candles_min_1.bi5")


def test_build_m1_drops_zero_volume_and_joins_ask(tmp_path):
    day = dt.date(2021, 3, 4)
    bid = _m1(day)
    bid.iloc[2, bid.columns.get_loc("volume")] = 0.0  # flat filler minute
    ask = bid.copy()
    for c in ["open", "high", "low", "close"]:
        ask[c] = bid[c] + 0.25
    for side, df in (("BID", bid), ("ASK", ask)):
        p = dk.raw_path(tmp_path, "XAUUSD", day, side)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(dk.encode_candles(df, day, 1000.0))
    m1 = dk.build_m1("XAUUSD", day, day, tmp_path)
    assert len(m1) == 4
    np.testing.assert_allclose(m1["spread_open"], 0.25, atol=1e-9)


def test_server_time_ny_close_alignment():
    winter = pd.DatetimeIndex([pd.Timestamp("2024-01-10 22:00", tz="UTC")])
    summer = pd.DatetimeIndex([pd.Timestamp("2024-07-10 21:00", tz="UTC")])
    assert to_server_time(winter)[0] == pd.Timestamp("2024-01-11 00:00")
    assert to_server_time(summer)[0] == pd.Timestamp("2024-07-11 00:00")


def test_resample_ohlc_and_daily_boundaries():
    m1 = generate_m1("2024-07-01", "2024-07-06", seed=5)
    m5 = resample_bars(m1, "M5")
    first = m1.iloc[:5]
    assert m5.index[0] == first.index[0]
    row = m5.iloc[0]
    assert row["open"] == first["open"].iloc[0] and row["close"] == first["close"].iloc[-1]
    assert row["high"] == first["high"].max() and row["low"] == first["low"].min()
    d1 = load_timeframe(m1, "D1")
    # summer: the trading day starts 17:00 New York = 21:00 UTC = 00:00 server time
    assert (d1.index.hour == 21).all()
    assert (to_server_time(d1.index).hour == 0).all()
    assert len(d1) == 5
    h4 = resample_bars(m1, "H4")
    assert (to_server_time(h4.index).hour % 4 == 0).all()
    np.testing.assert_allclose(h4["high"].max(), m1["high"].max())


def test_quality_report_flags_problems():
    m1 = generate_m1("2024-01-08", "2024-01-10", seed=1)
    assert quality_report(m1)["ok"]
    bad = m1.copy()
    bad.iloc[10, bad.columns.get_loc("high")] = bad.iloc[10]["low"] - 1  # high < low
    bad.iloc[20, bad.columns.get_loc("close")] *= 1.2  # bad tick: +20% then back
    bad.iloc[20, bad.columns.get_loc("high")] = bad.iloc[20]["close"]
    bad = pd.concat([bad, bad.iloc[[5]]]).sort_index()  # duplicate
    rep = quality_report(bad)
    assert not rep["ok"]
    assert rep["duplicate_timestamps"] == 1
    assert rep["ohlc_inconsistent"] >= 1
    assert rep["return_spikes"] >= 1


def test_quality_gaps_are_resolution_safe():
    idx = pd.DatetimeIndex(["2024-01-08 10:00", "2024-01-08 10:01", "2024-01-08 13:01"], tz="UTC").as_unit("us")
    df = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}, index=idx)
    rep = quality_report(df)
    assert rep["gaps_total"] == 1 and rep["largest_unexpected_gaps"][0]["minutes"] == pytest.approx(180)


def test_cross_check_daily():
    idx = pd.bdate_range("2023-01-02", periods=100)
    a = pd.Series(1800 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 100))), index=idx)
    res = cross_check_daily(a, a * 1.001)
    assert res["ok"] and res["daily_return_corr"] > 0.999


def test_synthetic_is_flagged():
    m1 = generate_m1("2024-01-08", "2024-01-09")
    assert is_synthetic(m1)


def test_hourly_month_file_and_spread_model(tmp_path):
    y, m = 2021, 3
    base = dt.date(y, m, 1)
    idx = pd.Timestamp(base, tz="UTC") + pd.to_timedelta(np.arange(48), unit="h")
    p = 1700 + np.arange(48) * 0.1
    bid = pd.DataFrame({"open": p, "high": p + 1, "low": p - 1, "close": p + 0.05, "volume": 1.0},
                       index=pd.DatetimeIndex(idx, name="time"))
    bid.iloc[5, bid.columns.get_loc("volume")] = 0.0
    ask = bid.copy()
    for c in ["open", "high", "low", "close"]:
        ask[c] = bid[c] + 0.3
    for side, df in (("BID", bid), ("ASK", ask)):
        f = dk.raw_month_path(tmp_path, "XAUUSD", y, m, side)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(dk.encode_candles(df, base, 1000.0))
    assert dk.month_url("XAUUSD", 2021, 3, "BID").endswith("/2021/02/BID_candles_hour_1.bi5")
    h1 = dk.build_h1("XAUUSD", base, base, tmp_path)
    assert len(h1) == 47 and h1.index[0] == idx[0]
    np.testing.assert_allclose(h1["spread_open"], 0.3, atol=1e-9)
    model = dk.spread_model(h1)
    m1 = _m1(dt.date(2021, 3, 2)).assign(spread_open=np.nan, spread_close=np.nan)
    filled = dk.apply_spread_model(m1, model)
    np.testing.assert_allclose(filled["spread_open"], 0.3, atol=1e-9)
    assert filled["spread_modelled"].all()


def test_histdata_parser_time_conventions(tmp_path):
    import zipfile
    from goldlab.data import histdata as hd
    csv = "20160103 170100;1066.30;1066.31;1064.30;1064.42;0\n20160703 170100;1340.0;1341.0;1339.5;1340.5;0\n"
    p = tmp_path / "HISTDATA_ASCII_XAUUSD_M1_2016.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("DAT_ASCII_XAUUSD_M1_2016.csv", csv)
    df = hd.parse_zip(p)
    # <= 2018: New York local time (UTC-5 winter, UTC-4 summer) - verified against Dukascopy
    assert list(df.index) == [pd.Timestamp("2016-01-03 22:01", tz="UTC"), pd.Timestamp("2016-07-03 21:01", tz="UTC")]
    assert df["close"].tolist() == [1064.42, 1340.5]
    # >= 2019: switches on EUROPEAN DST dates (CET - 6h). 2020-03-15 lies between the US
    # (Mar 8) and EU (Mar 29) switch dates -> still UTC-5 in this convention
    csv2 = "20200315 170000;1;1;1;1;0\n20200405 170000;1;1;1;1;0\n"
    p2 = tmp_path / "HISTDATA_ASCII_XAUUSD_M1_2020.zip"
    with zipfile.ZipFile(p2, "w") as z:
        z.writestr("DAT_ASCII_XAUUSD_M1_2020.csv", csv2)
    d2 = hd.parse_zip(p2)
    assert list(d2.index) == [pd.Timestamp("2020-03-15 22:00", tz="UTC"), pd.Timestamp("2020-04-05 21:00", tz="UTC")]


def test_spread_model_uses_nearest_year():
    idx = pd.MultiIndex.from_tuples([(2024, h) for h in range(24)] + [(2025, h) for h in range(24)])
    model = pd.Series([0.3] * 24 + [0.6] * 24, index=idx)
    t = pd.DatetimeIndex([pd.Timestamp("2026-05-05 10:00", tz="UTC"), pd.Timestamp("2024-05-05 10:00", tz="UTC")])
    m1 = pd.DataFrame({"open": [1.0, 1.0], "close": [1.0, 1.0]}, index=t)
    out = dk.apply_spread_model(m1, model)
    assert out["spread_open"].tolist() == [0.6, 0.3]  # 2026 -> nearest observed year 2025
