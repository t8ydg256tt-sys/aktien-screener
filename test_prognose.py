import numpy as np
import pandas as pd
import pytest

import prognose as P
from test_analyse import zufallskurse


@pytest.fixture(autouse=True)
def kurze_lernphase(monkeypatch):
    monkeypatch.setattr(P, "MIN_TAGE", 500)


def test_saison_erkennt_muster():
    c = zufallskurse(2600, 10)
    r = np.log(c).diff().fillna(0)
    r.loc[r.index.month == 3, "A0"] += 0.02
    merk, jahre, plus, _ = P.saison(np.exp(r.cumsum()), 21)
    maerz = merk["saison_aktie"]["A0"][(c.index.month == 3) & (c.index.day <= 3) & (c.index.year >= 2027)]
    assert len(maerz) and (maerz == 1).all()
    assert jahre["A0"] == 9 and 0 <= plus["A0"] <= 9


def test_saison_nutzt_nur_vergangenheit():
    c = zufallskurse(2200, 10)
    ganz, kurz = P.saison(c, 63)[0], P.saison(c.iloc[:2000], 63)[0]
    for k in ganz:
        pd.testing.assert_series_equal(ganz[k].iloc[1999], kurz[k].iloc[-1])


def test_spanne_passt_zur_wahrscheinlichkeit():
    z = np.random.default_rng(0).normal(0.1, 1, 20000)
    for p in (0.3, 0.5, 0.7):
        verschoben = z - np.quantile(z, 1 - p)
        assert (verschoben > 0).mean() == pytest.approx(p, abs=0.001)
        assert P.spannen(z, np.array([p]))[0] == pytest.approx(np.quantile(verschoben, P.QUANTILE))


def test_regression_findet_bekannte_gewichte():
    r = np.random.default_rng(0)
    X = r.normal(size=(50000, 2))
    y = (r.random(50000) < P._sigmoid(0.3 + X @ [0.8, -0.5])).astype(float)
    assert P.lerne(X, y, 0) == pytest.approx([0.3, 0.8, -0.5], abs=0.05)


def _pruefung(close, h=21):
    X = P.merkmale(close, close.mean(axis=1))
    return P.pruefe(P.beispiele(close, X, P.schwankung(close), h), close.index, list(X), h)


def test_pruefung_lernt_nicht_aus_der_zukunft():
    c = zufallskurse(1600)
    gestoert = c.copy()
    gestoert.iloc[1400:] *= 3
    a, b = _pruefung(c), _pruefung(gestoert)
    jahr = c.index[1399].year  # in diesem Jahr beginnt die Störung, das Modell muss davor gleich bleiben
    a, b = a[(a.jahr <= jahr) & (a.pos < 1399)], b[(b.jahr <= jahr) & (b.pos < 1399)]
    assert len(a) > 0
    pd.testing.assert_series_equal(a.p, b.p)


def test_zufallskurse_ergeben_passende_spannen():
    t = _pruefung(zufallskurse(2200))
    assert t.drin_basis.mean() == pytest.approx(0.8, abs=0.06)


def test_kurze_historie_stuerzt_nicht_ab():
    c = zufallskurse(300)
    e = P.prognose(c, c.mean(axis=1))
    assert e["pruefung"] == {} and e["aktien"]["A0"] == {}


def test_ausgabe_ist_geordnet():
    c = zufallskurse(1600)
    e = P.prognose(c, c.mean(axis=1))
    for x in e["aktien"].values():
        for v in x.values():
            assert 0 < v["tief"] < v["mitte"] < v["hoch"] and 0 < v["p"] < 1
