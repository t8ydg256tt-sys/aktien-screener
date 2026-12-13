import numpy as np
import pandas as pd
import pytest

import analyse as an
import bilanz as B
import daten
import regeln as G
from test_analyse import zufallskurse


def test_ohne_stop_gleich_wie_analyse():
    c = zufallskurse()
    z = G.auswahl(c, 10)
    pd.testing.assert_series_equal(G.simuliere(c, c, c, z, 0.002), an.simuliere(c, z, 0.002))


def test_stop_begrenzt_verlust_und_parkt_in_cash():
    c = pd.DataFrame({"X": [100.0, 100, 90, 50, 200]}, index=pd.bdate_range("2024-01-01", periods=5))
    ab = pd.DataFrame(0.05, c.index, c.columns)
    s = G.simuliere(c, c + 6, c - 6, {c.index[0]: pd.Series({"X": 1.0})}, 0.0, ab)
    assert s.tolist() == pytest.approx([1, 0.95, 0.95, 0.95])


def test_umbau_nach_stop_kostet_neuen_kauf():
    c = pd.DataFrame({"X": [100.0, 100, 80, 80, 80]}, index=pd.bdate_range("2024-01-01", periods=5))
    g = pd.Series({"X": 1.0})
    s = G.simuliere(c, c, c, {c.index[0]: g, c.index[2]: g}, 0.01, pd.DataFrame(0.05, c.index, c.columns))
    assert s.iloc[-1] == pytest.approx(0.99 * 0.80 * 0.99 * 0.99)


def verlauf(zeilen):
    v = pd.DataFrame(zeilen, columns=["datum", "ticker", "signal"]).assign(regeln="")
    v["tag"] = pd.to_datetime(v.datum, format="%d.%m.%Y")
    return v


def test_bilanz_kauft_am_folgetag_und_vergleicht_mit_etf():
    i = pd.bdate_range("2024-01-01", periods=30)
    k = pd.DataFrame({"X": [50.0, 100] + [110.0] * 28}, index=i)
    etf = pd.Series([100.0, 100] + [105.0] * 28, index=i)
    e = B.werte_aus(verlauf([("01.01.2024", "X", an.KAUF), ("02.01.2024", "X", an.KAUF)]), k, etf)
    monat = next(g for g in e["gruppen"] if g["zeitraum"] == "1 Monat")
    assert monat["faelle"] == 1  # zweites Signal derselben Woche zählt nicht
    assert (monat["rendite"], monat["mehr"]) == (pytest.approx(0.10), pytest.approx(0.05))


def test_bilanz_ohne_abgelaufene_zeit():
    i = pd.bdate_range("2024-01-01", periods=3)
    e = B.werte_aus(verlauf([("03.01.2024", "X", an.HALTEN)]), pd.DataFrame({"X": [1.0, 1, 1]}, index=i), pd.Series([1.0] * 3, index=i))
    assert e["gruppen"] == [] and e["wochen"] == 1


def test_signalwechsel():
    w = B.wechsel(verlauf([("01.01.2024", "X", "Halten"), ("02.01.2024", "X", "Meiden"), ("03.01.2024", "X", "Meiden"), ("03.01.2024", "Y", "Halten")]))
    assert w == {"X": dict(seit="02.01.2024", vorher="Halten", durch_regeln=False), "Y": dict(seit="03.01.2024", vorher=None, durch_regeln=False)}


def test_fundamentaldaten_werden_nicht_doppelt_gesammelt(tmp_path):
    p = tmp_path / "f.csv"
    daten.sammle_fundamentaldaten({"X": {"_zeit": 1e9, "forwardPE": 10}}, p)
    daten.sammle_fundamentaldaten({"X": {"_zeit": 1e9, "forwardPE": 10}}, p)
    daten.sammle_fundamentaldaten({"X": {"_zeit": 1e9 + 2e5, "forwardPE": 11}}, p)
    daten.sammle_fundamentaldaten({"X": {"_zeit": 1e9 + 7e5, "forwardPE": 12}}, p)
    assert pd.read_csv(p).forwardPE.tolist() == [10, 12]


def test_pruefspeicher(tmp_path):
    p, ruf = tmp_path / "p.json", []
    def rechne():
        ruf.append(1)
        return {"a": 1}
    daten.Pruefspeicher(p)("x", rechne)
    assert daten.Pruefspeicher(p)("x", rechne) == {"a": 1} and len(ruf) == 1
    daten.Pruefspeicher(p, neu=True)("x", rechne)
    assert len(ruf) == 2


def test_regeltest_mit_kleiner_watchlist():
    c = zufallskurse(900, 5)
    cfg = dict(backtest_positionen=10, backtest_kosten_pro_umsatz=0.002, stop_in_atr=2.5)
    assert G.pruefe(c, c, c, c > 0, cfg) is None


def test_leeres_ergebnis_wird_nicht_gemerkt(tmp_path):
    p = tmp_path / "p.json"
    daten.Pruefspeicher(p)("x", dict)
    assert daten.Pruefspeicher(p)("x", lambda: {"a": 1}) == {"a": 1}


def test_pence_werden_in_euro_umgerechnet(monkeypatch):
    import screener
    i = pd.bdate_range("2024-01-01", periods=3)
    monkeypatch.setattr(daten, "kurse", lambda t, z: {"Close": pd.DataFrame({x: [0.8, 0.8, 0.8] for x in t}, index=i)})
    fx, _ = screener.wechselkurse(["GBp"], i)
    assert fx["GBp"].iloc[-1] == pytest.approx(80) and fx["EUR"].iloc[-1] == 1


def test_kursspeicher_rechnet_split_und_dividende_zurueck():
    i = pd.bdate_range("2024-01-01", periods=6)
    alt = pd.DataFrame({"S": [100.0, 102, 104, 106, np.nan, np.nan], "N": [10.0, 11, 12, 13, np.nan, np.nan]}, index=i)[:4]
    neu = pd.DataFrame({"S": [52.0, 53, 54, 55], "N": [12.0, 13, 14, 15]}, index=i[2:])
    k, offen = daten.ergaenze({"Close": alt}, {"Close": neu})
    assert not offen and k["Close"].S.tolist() == [50, 51, 52, 53, 54, 55] and k["Close"].N.tolist() == [10, 11, 12, 13, 14, 15]


def test_kursspeicher_meldet_aktien_ohne_ueberschneidung():
    i = pd.bdate_range("2024-01-01", periods=4)
    alt, neu = pd.DataFrame({"X": [1.0, 2]}, index=i[:2]), pd.DataFrame({"X": [3.0, 4]}, index=i[2:])
    assert daten.ergaenze({"Close": alt}, {"Close": neu})[1] == ["X"]


def test_fehlende_fundamentaldaten_werden_nachgeladen(tmp_path, monkeypatch):
    rufe = {}

    class Ticker:
        def __init__(self, t):
            rufe[t] = rufe.get(t, 0) + 1
            self.info = {} if t == "LAHM" and rufe[t] <= 2 else {"marketCap": 1}

    monkeypatch.setattr(daten.yf, "Ticker", Ticker)
    monkeypatch.setattr(daten.time, "sleep", lambda s: None)
    monkeypatch.setattr(daten, "CACHE", tmp_path / "f.json")
    monkeypatch.setattr(daten, "sammle_fundamentaldaten", lambda cache: None)
    e = daten.fundamentaldaten(["GUT", "LAHM"], 24)
    assert e["GUT"]["marketCap"] == e["LAHM"]["marketCap"] == 1 and rufe == {"GUT": 1, "LAHM": 3}


def test_handelsumsatz_in_euro_und_auffaelliges_volumen():
    import volumen
    i = pd.bdate_range("2024-01-01", periods=80)
    c, v = pd.Series(200.0, i), pd.Series(1000.0, i)
    assert volumen.werte_aus(c, v, 100) == dict(umsatz=2000.0, faktor=1.0, auffaellig=False)
    v.iloc[-5:] = 3000
    e = volumen.werte_aus(c, v, 100)
    assert e["umsatz"] == 2000 and e["faktor"] == 3 and e["auffaellig"]
    assert volumen.werte_aus(c, v * 0, 100) is None and volumen.werte_aus(c, v, None) is None
    assert volumen.werte_aus(c[:10], v[:10], 100) is None


def test_split_erhoeht_die_alte_stueckzahl():
    i = pd.bdate_range("2024-01-01", periods=3)
    alt = {"Close": pd.DataFrame({"S": [100.0, 100]}, i[:2]), "Volume": pd.DataFrame({"S": [10.0, 10]}, i[:2])}
    neu = {"Close": pd.DataFrame({"S": [50.0, 50]}, i[1:]), "Volume": pd.DataFrame({"S": [20.0, 20]}, i[1:])}
    assert daten.ergaenze(alt, neu)[0]["Volume"].S.tolist() == [20, 20, 20]
