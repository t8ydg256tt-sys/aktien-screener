import numpy as np
import pandas as pd
import pytest

import muster


def kurse(jahre=15, seed=0, drift=0.0):
    idx = pd.bdate_range("2008-01-01", periods=jahre * 261)
    r = np.random.default_rng(seed).normal(drift, 0.01, len(idx))
    return pd.Series(100 * np.exp(np.cumsum(r)), idx)


def test_zufall_tiefststand_ist_an_den_raendern_am_hoechsten():
    z = muster.zufall_tiefststand(5)
    assert sum(z) == pytest.approx(1)
    assert z[0] == z[4] == pytest.approx(0.2734, abs=1e-3) and z[2] == min(z)


def test_zufall_tiefststand_passt_zur_simulation():
    k = np.cumsum(np.random.default_rng(1).normal(size=(40000, 5)), axis=1)
    assert np.bincount(k.argmin(axis=1)) / 40000 == pytest.approx(muster.zufall_tiefststand(5), abs=0.01)


def test_reiner_zufall_ist_kaum_auffaellig():
    n = sum(x["auffaellig"] for s in range(20) for t in ("woche", "monat", "jahr") for x in muster.werte_aus(kurse(seed=s))[t])
    assert n <= 5  # 400 Prüfungen


def test_steigender_kurs_allein_ist_kein_muster():
    m = muster.werte_aus(kurse(drift=0.002))
    assert not any(x["auffaellig"] for x in m["woche"] + m["monat"])


def test_guenstiger_montag_wird_gefunden():
    k = kurse()
    m = muster.werte_aus(k.where(k.index.dayofweek != 0, k * 0.99))
    assert m["woche"][0]["auffaellig"] and m["woche"][0]["abstand"] < 0 and m["woche"][0]["nutzbar"]
    assert m["woche"][0]["tief"] > m["woche"][0]["tief_zufall"] + 0.1


def test_guenstiger_monatsanfang_wird_gefunden():
    k = kurse()
    m = muster.werte_aus(k.where(k.index.day > 10, k * 0.97))
    assert m["monat"][0]["auffaellig"] and m["monat"][0]["abstand"] < 0


def test_starker_kalendermonat_wird_gefunden():
    idx = pd.bdate_range("2005-01-01", periods=20 * 261)
    r = np.random.default_rng(3).normal(0, 0.005, len(idx)) + np.where(idx.month == 4, 0.003, 0)
    m = muster.werte_aus(pd.Series(np.exp(np.cumsum(r)), idx))
    # Der starke April hebt den Schnitt, andere Monate können dadurch knapp darunter auffallen
    assert m["jahr"][3]["auffaellig"] and max(m["jahr"], key=lambda x: abs(x["t_wert"])) is m["jahr"][3]
    assert m["jahr"][3]["plus"] >= 17


def test_kleines_muster_ist_auffaellig_aber_nicht_nutzbar():
    idx = pd.bdate_range("2005-01-01", periods=20 * 261)
    r = np.random.default_rng(4).normal(0, 0.002, len(idx))
    k = pd.Series(np.exp(np.cumsum(r)), idx)
    x = muster.werte_aus(k.where(idx.dayofweek != 0, k * 0.999))["woche"][0]
    assert x["auffaellig"] and not x["nutzbar"]


def test_zu_wenig_daten():
    assert muster.werte_aus(kurse().iloc[:100]) == {}
    assert "jahr" not in muster.werte_aus(kurse(jahre=4))
