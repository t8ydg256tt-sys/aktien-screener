import json

import numpy as np
import pandas as pd
import pytest

import maerkte as M
from test_analyse import CFG, zufallskurse


def test_richtung():
    i = pd.bdate_range("2020-01-01", periods=300)
    c = pd.DataFrame({"auf": np.linspace(100, 200, 300), "ab": np.linspace(200, 100, 300)}, index=i)
    assert M.richtung(c).iloc[-1].tolist() == [1, -1]
    assert M.richtung(c).iloc[100].tolist() == [0, 0]  # zu wenig Historie


def test_trendpruefung_erkennt_fortsetzung():
    i = pd.bdate_range("2020-01-01", periods=600)
    c = pd.DataFrame({"auf": np.linspace(100, 200, 600), "ab": np.linspace(200, 100, 600)}, index=i)
    t = M.pruefe_trend(c)
    assert t["auf"]["weiter"] == t["ab"]["weiter"] == 1 and t["alle_steigen"] == pytest.approx(0.5)


def test_auswertung_auch_bei_fehlendem_wert():
    c = zufallskurse(2600, len(M.WERTE))
    c.columns = list(M.WERTE)
    c["GC=F"] = np.nan
    e = M.werte_aus({"Close": c, "High": c * 1.01, "Low": c * 0.99}, c["SI=F"], CFG)
    assert len(e["werte"]) == len(M.WERTE) - 1 and set(e["gruppen"]) == {"Edelmetalle", "Rohstoffe", "Währungen", M.KRYPTO}
    json.dumps(e)


def test_bereinigung_entfernt_nur_fehlkurse():
    i = pd.date_range("2015-01-05", periods=12)  # Montag bis Freitag der Folgewoche
    c = pd.DataFrame({"EURUSD=X": 1.0, "EURCHF=X": 1.2, "CL=F": 50.0}, index=i)
    c.loc["2015-01-07", "EURUSD=X"] = 1.17  # ein Tag daneben: Fehlkurs
    c.loc["2015-01-13":, "EURCHF=X"] = 1.0  # bleibt unten: echter Sprung
    c.loc["2015-01-07", "CL=F"] = 30.0      # Rohstoffe bleiben unverändert
    b = M.bereinige({"Close": c, "High": c, "Low": c})
    assert len(b["Close"]) == 10 and b["Close"].index.dayofweek.max() == 4
    assert b["Close"]["EURUSD=X"].isna().sum() == 1 and np.isnan(b["High"].loc["2015-01-07", "EURUSD=X"])
    assert b["Close"][["EURCHF=X", "CL=F"]].notna().all().all()
