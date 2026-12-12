import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import analyse as an

CFG = json.loads((Path(__file__).parent / "config.json").read_text(encoding="utf-8"))


def zufallskurse(n=900, k=30, seed=1):
    r = np.random.default_rng(seed).normal(0.0004, 0.015, (n, k))
    return pd.DataFrame(100 * np.exp(r.cumsum(axis=0)), index=pd.bdate_range("2020-01-01", periods=n),
                        columns=[f"A{i}" for i in range(k)])


def aktie(**kw):
    return dict(kurs=110.0, sma50=105.0, sma200=95.0, score=75.0, atr=2.0,
                rsi=55.0, tage_bis_zahlen=40, markt_schwach=False) | kw


def test_technik_schaut_nicht_in_die_zukunft():
    c = zufallskurse()
    ganz = an.technik(c)["score"].iloc[599]
    pd.testing.assert_series_equal(ganz, an.technik(c.iloc[:600])["score"].iloc[-1])


def test_backtest_schaut_nicht_in_die_zukunft():
    c = zufallskurse()
    gestoert = c.copy()
    gestoert.iloc[700:] *= np.random.default_rng(5).uniform(0.5, 2, (200, 30))
    a, _ = an.backtest(c, 10, 0.002)
    b, _ = an.backtest(gestoert, 10, 0.002)
    tag = c.index[699]
    pd.testing.assert_series_equal(a[:tag], b[:tag])


def test_simulation_rechnet_rendite_und_kosten():
    c = pd.DataFrame({"X": [50.0, 100, 110, 121]}, index=pd.bdate_range("2024-01-01", periods=4))
    s = an.simuliere(c, {c.index[0]: pd.Series({"X": 1.0})}, 0.01)
    # Der Sprung 50->100 liegt vor dem Einstieg und darf nicht zählen
    assert s.iloc[-1] == pytest.approx(0.99 * 1.21)


def test_simulation_umbau_ist_lueckenlos():
    c = zufallskurse(50, 2)
    g = pd.Series({"A0": 0.5})
    s = an.simuliere(c, {c.index[0]: g, c.index[20]: g}, 0.0)
    assert s.index.is_unique and len(s) == 49
    assert s.pct_change().abs().max() < 0.05


def test_rsi_grenzen():
    assert an.rsi(pd.Series(range(1, 100), dtype=float)) == 100
    assert an.rsi(pd.Series(range(100, 1, -1), dtype=float)) == pytest.approx(0)


def test_atr_konstante_spanne():
    c = pd.Series([100.0] * 60)
    assert an.atr(c + 1, c - 1, c) == pytest.approx(2)


@pytest.mark.parametrize("aenderung,erwartet", [
    ({}, an.KAUF),
    ({"rsi": 80.0}, an.KAUF),  # Technik ist nur Hinweis
    ({"kurs": 125.0}, an.KAUF),
    ({"tage_bis_zahlen": 3}, an.WARTEN),
    ({"markt_schwach": True}, an.KAUF),
    ({"score": math.nan}, an.KEINE),
    ({"kurs": 80.0, "sma50": 90.0}, an.KAUF),
    ({"score": 50.0}, an.HALTEN),
    ({"score": 30.0}, an.MEIDEN),
    ({"score": 42.0, "kurs": 80.0, "sma50": 90.0}, an.HALTEN),
    ({"sma200": math.nan}, an.KEINE),
])
def test_signalregeln(aenderung, erwartet):
    assert an.signal(aktie(**aenderung), CFG)[0] == erwartet


def test_abwaertstrend_bleibt_als_hinweis_sichtbar():
    assert any("Abwärtstrend" in w for w in an.signal(aktie(kurs=80.0, sma50=90.0), CFG)[2])


def test_verlust_gilt_nicht_als_guenstig():
    roh = pd.DataFrame({f"T{i}": an.kennzahlen(dict(
        forwardPE=p, returnOnEquity=.1, profitMargins=.1, revenueGrowth=.1)) for i, p in enumerate([-5, 10, 30])}).T
    f = an.fundamental(roh, pd.Series("x", index=roh.index))
    assert f["Bewertung"]["T1"] > f["Bewertung"]["T2"] > f["Bewertung"]["T0"]


def test_lueckenhafte_fundamentaldaten_ohne_punktzahl():
    roh = pd.DataFrame({"A": an.kennzahlen({"forwardPE": 10}), "B": an.kennzahlen({})}).T
    assert an.fundamental(roh, pd.Series("x", index=roh.index))["score"].isna().all()


def test_plan_chance_risiko():
    p = an.plan(100, 2, CFG)
    assert (p["stop"], p["ziel"]) == (95, 110)


def test_vergangene_quartalszahlen_werden_ignoriert():
    ts = pd.Timestamp("2026-01-10").timestamp()
    assert an.tage_bis(ts, date(2026, 1, 5)) == 5
    assert an.tage_bis(ts, date(2026, 1, 20)) is None


def test_marktfilter_laesst_sich_einschalten():
    assert an.signal(aktie(markt_schwach=True), CFG | {"marktfilter_blockiert": True})[0] == an.WARTEN
