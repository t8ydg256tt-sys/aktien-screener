"""Prüft, ob Stop-Loss und Marktfilter dem Auswahlverfahren historisch geholfen haben.

Eine Regel gilt nur als hilfreich, wenn sie die Sharpe-Ratio (Ertrag je Schwankung)
in beiden Hälften des Testzeitraums verbessert hat.
"""
import numpy as np
import pandas as pd

import analyse as an


def atr_tabelle(close, high, low, n: int = 14) -> pd.DataFrame:
    vor = close.shift()
    tr = np.fmax(np.fmax((high - low).to_numpy(), (high - vor).abs().to_numpy()), (low - vor).abs().to_numpy())
    return pd.DataFrame(tr, close.index, close.columns).ewm(alpha=1 / n, adjust=False).mean().where(close.notna())


def auswahl(close: pd.DataFrame, n: int, erlaubt: pd.DataFrame | None = None) -> dict:
    """Am Monatsende die n technisch stärksten Aktien; nicht besetzte Plätze bleiben Cash."""
    t = an.technik(close)
    gueltig = t["score"].notna() & t["mom12"].notna()
    bereit = gueltig.index[gueltig.sum(axis=1) >= max(2 * n, 20)]
    tage = pd.Series(bereit, index=bereit)
    ziele = {}
    for d in tage.groupby([bereit.year, bereit.month]).last()[:-1]:
        ok = gueltig.loc[d] & (close.loc[d] > t["sma200"].loc[d])
        if erlaubt is not None:
            ok &= erlaubt.loc[d]
        ziele[d] = pd.Series(1 / n, index=t["score"].loc[d][ok].nlargest(n).index, dtype=float)
    return ziele


def simuliere(close, high, low, ziele: dict, kosten: float, abstand: pd.DataFrame | None = None) -> pd.Series:
    """Wie analyse.simuliere, optional mit Stop je Position.

    'abstand' ist der Stop-Abstand als Anteil vom Kurs am Signaltag. Nach einem Stop
    bleibt das Geld bis zum nächsten Monatsumbau in Cash.
    """
    tage = close.index
    paare = [(tage.get_loc(t) + 1, t, g) for t, g in ziele.items() if tage.get_loc(t) + 1 < len(tage)]
    kapital, alt, teile = 1.0, pd.Series(dtype=float), []
    for i, (start, t, g) in enumerate(paare):
        letzter = i == len(paare) - 1
        ende = len(tage) - 1 if letzter else paare[i + 1][0]
        kapital *= 1 - g.sub(alt, fill_value=0).abs().sum() * kosten
        basis = close[g.index].iloc[start]
        faktor = (close[g.index].iloc[start:ende + 1] / basis).ffill().to_numpy(copy=True)
        raus = np.zeros(len(g), dtype=bool)
        if abstand is not None:
            for j, x in enumerate(g.index):
                stop = basis[x] * (1 - abstand.at[t, x])
                tief = low[x].to_numpy()[start + 1:ende + 1]
                treffer = np.flatnonzero(tief <= stop)
                if len(treffer):
                    s = start + 1 + treffer[0]
                    # Bei einem Kurssprung unter den Stop gibt es nur noch den schlechteren Kurs
                    aus = np.fmin(stop, high[x].iat[s]) / basis[x] * (1 - kosten)
                    faktor[treffer[0] + 1:, j] = aus
                    raus[j] = True
        einzel = faktor * g.to_numpy()
        wert = einzel.sum(axis=1) + (1 - g.sum())
        verlauf = pd.Series(kapital * wert, index=tage[start:ende + 1])
        teile.append(verlauf if letzter else verlauf.iloc[:-1])
        kapital = float(verlauf.iloc[-1])
        alt = pd.Series(np.where(raus, 0.0, einzel[-1] / wert[-1]), index=g.index)
    return pd.concat(teile)


def pruefe(close, high, low, markt_ok: pd.DataFrame, cfg: dict) -> dict | None:
    """markt_ok: je Tag und Aktie, ob der Heimatindex über seiner 200-Tage-Linie liegt."""
    n, kosten = cfg["backtest_positionen"], cfg["backtest_kosten_pro_umsatz"]
    abstand = (cfg["stop_in_atr"] * atr_tabelle(close, high, low) / close).clip(upper=0.9)
    ohne, mit = auswahl(close, n), auswahl(close, n, markt_ok)
    if len(ohne) < 24:  # unter zwei Jahren oder zu wenige Aktien
        return None
    reihen = {"ohne": simuliere(close, high, low, ohne, kosten),
              "stop": simuliere(close, high, low, ohne, kosten, abstand),
              "filter": simuliere(close, high, low, mit, kosten),
              "beide": simuliere(close, high, low, mit, kosten, abstand)}
    halb = len(reihen["ohne"]) // 2
    out = {}
    for name, w in reihen.items():
        out[name] = an.statistik(w) | dict(sharpe_1=an.statistik(w.iloc[:halb])["sharpe"],
                                           sharpe_2=an.statistik(w.iloc[halb:])["sharpe"])
    for name in ("stop", "filter", "beide"):
        out[name]["hilft"] = bool(all(out[name][s] > out["ohne"][s] for s in ("sharpe_1", "sharpe_2")))
    i = reihen["ohne"].index
    return dict(von=int(i[0].year), bis=int(i[-1].year), mitte=int(i[halb].year), varianten=out)
