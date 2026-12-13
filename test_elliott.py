import numpy as np
import pandas as pd
import pytest

import analyse as an
import elliott as E
import faktoren as F


def punkte(*k, start=-1):
    return [(i, float(v), start * (-1) ** i) for i, v in enumerate(k)]


def linie(*ecken, n=15):
    return np.concatenate([np.linspace(a, b, n, endpoint=False) for a, b in zip(ecken, ecken[1:])] + [[ecken[-1]]])


@pytest.mark.parametrize("k,lage,richtung", [
    ((100, 120, 110), 3, 1),
    ((100, 120, 110, 150), 4, -1),
    ((100, 120, 110, 150, 135), 5, 1),
    ((100, 120, 110, 150, 135, 160), 6, -1),
    ((100, 120, 110, 150, 135, 160, 140, 150, 130), 9, 1),
])
def test_wellen_werden_erkannt_und_gespiegelt(k, lage, richtung):
    d = E.deute(punkte(*k))
    assert (d["n"], d["impuls"], d["richtung"]) == (lage, 1, richtung)
    g = E.deute(punkte(*[300 - x for x in k], start=1))
    assert (g["n"], g["impuls"], g["richtung"]) == (lage, -1, -richtung)
    assert g["ziel"] == pytest.approx(300 - d["ziel"]) and g["grenze"] == pytest.approx(300 - d["grenze"])


def test_grundregeln_schliessen_falsche_zaehlungen_aus():
    assert E.deute(punkte(100, 120, 95)) is None                       # Welle 2 unter dem Start
    assert E.deute(punkte(100, 120, 110, 150, 115)) is None            # Welle 4 überschneidet Welle 1
    assert E.deute(punkte(100, 130, 120, 140, 135, 170))["n"] != 6     # Welle 3 ist die kürzeste


def test_zaehlung_schaut_nicht_in_die_zukunft_und_verfaellt():
    k = linie(100, 120, 110, 150, 135, 152)
    u = np.full(len(k), 0.08)
    ganz = E.zaehle(k, u)[0]
    for n in (20, 40, 60, 70):
        assert (E.zaehle(k[:n], u[:n])[0] == ganz[:n]).all()
    assert ganz[-1] == 5
    # Während Welle 4 unter das Hoch von Welle 1: die Zählung gilt nicht mehr
    assert E.zaehle(linie(100, 120, 110, 150, 118), np.full(61, 0.08))[0][-1] == 0


def test_elliott_findet_in_zufallskursen_keinen_vorteil():
    r = np.random.default_rng(3).normal(0.0003, 0.02, (3000, 40))
    c = pd.DataFrame(100 * np.exp(r.cumsum(axis=0)), index=pd.bdate_range("2010-01-01", periods=3000)).rename(columns=str)
    e = E.werte_aus(c)
    assert not e["pruefung"]["gesamt"]["nutzbar"] and e["aktien"]


def test_faktoren_ohne_blick_in_die_zukunft_und_mit_echtem_vorteil():
    rng = np.random.default_rng(1)
    i, n = pd.bdate_range("2010-01-01", periods=2500), 60
    ruhig = np.arange(n) < 20
    c = pd.DataFrame(100 * np.exp((np.where(ruhig, 0.001, 0) + rng.normal(0, np.where(ruhig, .008, .02), (2500, n))).cumsum(axis=0)), i).rename(columns=str)
    v = pd.DataFrame(rng.uniform(1e5, 2e5, c.shape), i, c.columns)
    eins = pd.Series(1.0, c.columns)
    t = F.tabelle(c, v, eins)
    pd.testing.assert_frame_equal(F.raenge(t, 999), F.raenge(F.tabelle(c.iloc[:1000], v.iloc[:1000], eins)))
    p = F.pruefe(c, t)
    assert p["ruhe"]["nutzbar"] and p["ruhe"]["schwankung"] < p["ruhe"]["schwankung_alle"]


def test_zusatzgruppe_aendert_die_punktzahl_im_angegebenen_anteil():
    info = dict(returnOnEquity=.1, profitMargins=.1, revenueGrowth=.1)
    roh = pd.DataFrame({f"T{i}": an.kennzahlen(info | dict(forwardPE=p)) for i, p in enumerate([10, 20, 30])}).T
    s = pd.Series("x", index=roh.index)
    ohne, z = an.fundamental(roh, s)["score"], pd.Series([100.0, 0, np.nan], roh.index)
    mit = an.fundamental(roh, s, {"Z": (z, 0.2)})["score"]
    assert mit["T0"] == pytest.approx(.8 * ohne["T0"] + 20) and mit["T1"] == pytest.approx(.8 * ohne["T1"]) and mit["T2"] == pytest.approx(ohne["T2"])
    pd.testing.assert_series_equal(an.fundamental(roh, s, {"Z": (z, 0.0)})["score"], ohne)
