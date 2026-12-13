import json

import numpy as np
import pandas as pd
import pytest

import bilanz as B
import daten
import faktoren as F
import punktetest as P


def welt(tage=420, n=150, bonus=0.0, seed=4):
    """Aktien mit fester Qualität. 'bonus' lässt gute Firmen je Tag besser laufen."""
    rng = np.random.default_rng(seed)
    i, namen = pd.bdate_range("2026-01-01", periods=tage), [f"A{j}" for j in range(n)]
    guete = np.linspace(-1, 1, n)
    k = pd.DataFrame(100 * np.exp((bonus * guete + rng.normal(0, .012, (tage, n))).cumsum(axis=0)), i, namen)
    v = pd.DataFrame(rng.uniform(1e5, 2e5, k.shape), i, namen)
    zeilen = [dict(datum=d.strftime("%Y-%m-%d"), ticker=x, sector="Technology", currency="EUR", financialCurrency="EUR", forwardPE=20 - 5 * g,
                   trailingPE=20, enterpriseToEbitda=10 - 3 * g, freeCashflow=5 + g, marketCap=100, returnOnEquity=.1 + .05 * g, profitMargins=.1 + .05 * g,
                   debtToEquity=50 - 20 * g, currentRatio=1 + .5 * g, revenueGrowth=.05 + .04 * g, earningsGrowth=.05 + .04 * g)
              for d in pd.date_range("2026-01-05", i[-1], freq="7D") for x, g in zip(namen, guete)]
    return pd.DataFrame(zeilen), k, F.tabelle(k, v, pd.Series(1.0, namen))


def test_punktetest_erkennt_echten_vorteil_und_bleibt_bei_zufall_vorsichtig():
    e = P.pruefe(*welt(bonus=0.001), "Z", 0.15)["zeitraeume"]["1 Monat"]
    assert e["urteil"]["nutzbar"] and e["vorteil"] > 0.005
    assert not P.pruefe(*welt(), "Z", 0.15)["zeitraeume"]["1 Monat"]["urteil"]["nutzbar"]


def test_punktetest_urteilt_erst_mit_genug_wochen():
    z = P.pruefe(*welt(tage=90), "Z", 0.15)["zeitraeume"]
    assert 0 < z["1 Monat"]["wochen"] < P.NOETIG and z["1 Monat"]["urteil"] is None
    assert P.pruefe(*welt(tage=20), "Z", 0.15)["zeitraeume"]["3 Monate"]["vorteil"] is None


def test_punktetest_nutzt_keine_spaeteren_firmenzahlen():
    v = pd.DataFrame(dict(datum=pd.to_datetime(["2026-01-05", "2026-01-12", "2025-01-01"]), ticker=["A", "A", "B"], forwardPE=[10, 99, 5])).sort_values("datum")
    s = P.stand_am(v, pd.Timestamp("2026-01-09"))
    assert s.index.tolist() == ["A"] and s.forwardPE["A"] == 10


def test_regelwechsel_trennt_die_bilanz():
    i = pd.bdate_range("2024-01-01", periods=30)
    k = pd.DataFrame({"X": np.linspace(100, 130, 30)}, i)
    v = pd.DataFrame(dict(datum=["01.01.2024", "08.01.2024"], ticker="X", signal=["Meiden", "Halten"], regeln=["alt", "neu"]))
    v["tag"] = pd.to_datetime(v.datum, format="%d.%m.%Y")
    e = B.werte_aus(v, k, pd.Series(1.0, i))
    assert e["seit"] == "08.01.2024" and e["frueher"] == dict(seit="01.01.2024", bis="01.01.2024")
    assert {g["signal"] for g in e["gruppen"]} == {"Halten"} and B.wechsel(v)["X"]["durch_regeln"]


def test_regelstand_haengt_nur_an_wirksamen_einstellungen():
    cfg = json.loads((daten.ORDNER / "config.json").read_text(encoding="utf-8-sig"))
    assert B.regelstand(cfg) == B.regelstand(cfg | {"depot_max_aktie": .5}) != B.regelstand(cfg | {"schwelle_kauf": 70})


def test_yahoo_ausfall_wird_mit_bekanntem_stand_gefuellt(tmp_path):
    heute = pd.Timestamp.now().strftime("%Y-%m-%d")
    zeile = dict(sector="Energy", currency="GBp", forwardPE=10, returnOnEquity=.2, profitMargins=.1, revenueGrowth=.1, marketCap=5)
    pd.DataFrame([zeile | dict(datum=heute, ticker="WEG"), zeile | dict(datum="2020-01-01", ticker="ALT")]).to_csv(tmp_path / "v.csv", index=False)
    (tmp_path / "n.json").write_text('{"WEG": "Weg AG"}', encoding="utf-8")
    jetzt = pd.Timestamp.now().timestamp()
    voll = dict(longName="Da AG", forwardPE=1, returnOnEquity=1, profitMargins=1, revenueGrowth=1, marketCap=1, _zeit=jetzt)
    e = daten.ergaenze_bekanntes({"WEG": {}, "ALT": {}, "DA": voll}, tmp_path / "v.csv", tmp_path / "n.json")
    assert e["WEG"]["returnOnEquity"] == .2 and e["WEG"]["_stand"] == heute and e["WEG"]["longName"] == "Weg AG"
    assert e["ALT"] == {} and e["DA"] == voll
    assert json.loads((tmp_path / "n.json").read_text(encoding="utf-8"))["DA"] == "Da AG"


def test_neue_kennzahl_verschiebt_keine_spalten(tmp_path):
    p = tmp_path / "f.csv"
    alt = [f for f in daten.FELDER if f not in ("longName", "shortName", "currentRatio")]
    pd.DataFrame([dict(datum="2020-01-01", ticker="X") | {f: 1 for f in alt}]).to_csv(p, index=False)
    daten.sammle_fundamentaldaten({"X": {f: 2 for f in daten.FELDER} | {"_zeit": pd.Timestamp.now().timestamp()}}, p)
    v = pd.read_csv(p)
    assert len(v) == 2 and v.earningsTimestampStart.tolist() == [1, 2] and np.isnan(v.currentRatio[0]) and v.currentRatio[1] == 2
