import json

import numpy as np
import pandas as pd
import pytest

import wochen as W
from test_analyse import zufallskurse


def test_angebrochene_woche_zaehlt_nicht():
    i = pd.bdate_range("2024-01-01", "2024-01-17")  # endet an einem Mittwoch
    c = pd.DataFrame({"X": [100.0] * 5 + [110.0] * 5 + [50.0] * 3}, index=i)
    r = W.renditen(c)
    assert r.index[-1] == pd.Timestamp("2024-01-12") and r["X"].iloc[-1] == pytest.approx(0.1)


def test_freitag_schliesst_die_woche_ab():
    c = pd.DataFrame({"X": np.arange(1.0, 11)}, index=pd.bdate_range("2024-01-01", periods=10))
    assert W.renditen(c)["X"].iloc[-1] == pytest.approx(1.0)


def _reihe(umkehr):
    """Zufällige Wochen; auf Wunsch holt jede Aktie die Hälfte der Vorwoche wieder auf."""
    e = np.random.default_rng(3).normal(0, 0.04, (700, 40))
    r = e.copy()
    for t in range(1, len(r)):
        r[t] -= umkehr * r[t - 1]
    return pd.DataFrame(r, index=pd.date_range("2010-01-01", periods=700, freq="W-FRI"))


def test_pruefung_findet_echte_umkehr_und_sonst_nichts():
    echt, zufall = W.pruefe(_reihe(0.5)), W.pruefe(_reihe(0.0))
    assert echt["gefallen"]["nutzbar"] and echt["gefallen"]["vorteil"] > 0 > echt["gestiegen"]["vorteil"]
    assert not zufall["gefallen"]["nutzbar"] and not zufall["gestiegen"]["nutzbar"]


def test_auswertung_und_zu_kurze_historie():
    c = zufallskurse(900, 5)
    c.loc[c.index[:-100], "A1"] = np.nan
    e = W.werte_aus(c)
    assert set(e["aktien"]) == {"A0", "A2", "A3", "A4"} and len(e["tage"]) == len(e["aktien"]["A0"]["verlauf"]) == 52
    a = e["aktien"]["A0"]
    assert a["schlechteste"] < 0 < a["ueblich"] < a["stark"] <= max(a["beste"], -a["schlechteste"])
    json.dumps(e)
