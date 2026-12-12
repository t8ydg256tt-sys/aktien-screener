import numpy as np
import pandas as pd
import pytest

import saison as S
from test_analyse import zufallskurse


def kurse(c):
    return S.Kurse(c, c * 1.005, c * 0.995)


def test_findet_eingebautes_muster():
    c = zufallskurse(3900, 5)
    r = np.log(c).diff().fillna(0)
    ende = c.index[-1]
    tage = (c.index.dayofyear - ende.dayofyear) % 365
    r.loc[(tage >= 15) & (tage <= 40), "A0"] += 0.02
    r.loc[(tage >= 15) & (tage <= 40), "A1"] -= 0.02
    k = kurse(np.exp(r.cumsum()))
    funde = {(x, ri): (t, n) for x, ri, _, _, t, n in S.suche(S.renditen(k, ende, range(1, 21)))}
    assert funde[(0, 1)][0] == funde[(0, 1)][1] >= 10
    assert funde[(1, -1)][0] == funde[(1, -1)][1] >= 10


def test_vorjahresfenster_enden_vor_dem_stichtag():
    c = zufallskurse(3900, 5)
    tag = c.index[3500]
    gestoert = c.copy()
    gestoert.iloc[3501:] *= 5
    a, b = (S.renditen(kurse(x), tag, range(1, 21)) for x in (c, gestoert))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("richtung,verlauf,erwartet,aus", [
    (1, [100, 105, 110], 0.10, False),
    (1, [100, 94, 120], -0.05, True),
    (-1, [100, 95, 90], 0.10, False),
    (-1, [100, 106, 80], -0.05, True),
])
def test_stop(richtung, verlauf, erwartet, aus):
    c = pd.DataFrame({"X": np.array(verlauf, float)}, index=pd.bdate_range("2024-01-01", periods=3))
    breit = S.Kurse(c, c + 2, c - 2)
    erg, gestoppt = S.mit_stop(breit, 0, 2, 0, richtung, 0.05)
    assert (erg, gestoppt) == (pytest.approx(erwartet), aus)


def test_kurssprung_ueber_den_stop_kostet_mehr():
    c = pd.DataFrame({"X": [100.0, 80, 80]}, index=pd.bdate_range("2024-01-01", periods=3))
    assert S.mit_stop(S.Kurse(c, c, c), 0, 2, 0, 1, 0.05)[0] == pytest.approx(-0.20)


def test_zufall_wird_nicht_bestaetigt():
    c = zufallskurse(5200, 25, seed=3)
    e = S.kalender(c, c * 1.005, c * 0.995)
    for p in e["pruefung"].values():
        # Muster versprechen >= 75 %, bei reinem Zufall bleibt davon fast nichts übrig
        assert p["versprochen"] >= 0.75 and p["eingetreten"] < 0.68
    for x in e["ereignisse"]:
        assert x["treffer"] / x["jahre"] >= 0.75
        assert (x["stop"] < c[x["ticker"]].iloc[-1]) == (x["richtung"] == "steigt")
