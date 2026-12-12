"""Trefferbilanz: Was wurde aus den Signalen, die das Tool wirklich ausgegeben hat?"""
import numpy as np
import pandas as pd

import analyse as an

HORIZONTE = {"1 Monat": 21, "3 Monate": 63}
MIN_WOCHEN = 12
ALTE_NAMEN = {"Kaufkandidat": an.KAUF}


def lies(pfad) -> pd.DataFrame:
    v = pd.read_csv(pfad, dtype={"datum": str})
    v["signal"] = v["signal"].replace(ALTE_NAMEN)
    v["tag"] = pd.to_datetime(v["datum"], format="%d.%m.%Y")
    return v.sort_values("tag", kind="stable")


def wechsel(v: pd.DataFrame) -> dict[str, dict]:
    """Je Aktie: seit wann das aktuelle Signal gilt und welches davor galt."""
    out = {}
    for x, g in v.groupby("ticker"):
        s, tage = g.signal.tolist(), g.datum.tolist()
        i = len(s) - 1
        while i > 0 and s[i - 1] == s[-1]:
            i -= 1
        out[x] = dict(seit=tage[i], vorher=s[i - 1] if i > 0 else None)
    return out


def werte_aus(v: pd.DataFrame, kurse_eur: pd.DataFrame, etf: pd.Series) -> dict:
    """Rendite in Euro je Signal, Kauf zum Schlusskurs des Folgetags, verglichen mit dem ETF.

    Pro Aktie und Kalenderwoche zählt nur das erste Signal, sonst würden häufige Starts
    dieselbe Bewegung mehrfach zählen.
    """
    kal = v.tag.dt.isocalendar()
    v = v.assign(woche=kal.year * 100 + kal.week).drop_duplicates(["ticker", "woche"])
    v = v[v.ticker.isin(kurse_eur.columns)]
    n = len(kurse_eur)
    ein = kurse_eur.index.searchsorted(v.tag, side="right")
    spalte = kurse_eur.columns.get_indexer(v.ticker)
    k, e = kurse_eur.to_numpy(), etf.to_numpy()
    zeilen = []
    for name, h in (HORIZONTE | {"bis heute": None}).items():
        aus = np.full(len(v), n - 1) if h is None else ein + h
        ok = (aus < n) & (ein < aus)
        r = k[aus[ok], spalte[ok]] / k[ein[ok], spalte[ok]] - 1
        m = e[aus[ok]] / e[ein[ok]] - 1
        zeilen.append(pd.DataFrame(dict(zeitraum=name, signal=v.signal.to_numpy()[ok], woche=v.woche.to_numpy()[ok],
                                        rendite=r, mehr=r - m)))
    t = pd.concat(zeilen).dropna()
    gruppen = [dict(zeitraum=z, signal=s, faelle=len(g), wochen=int(g.woche.nunique()), rendite=float(g.rendite.mean()),
                    mehr=float(g.mehr.mean()), besser=float((g.mehr > 0).mean()))
               for (z, s), g in t.groupby(["zeitraum", "signal"])]
    return dict(seit=v.tag.min().strftime("%d.%m.%Y") if len(v) else None, wochen=int(v.woche.nunique()), min_wochen=MIN_WOCHEN, gruppen=gruppen)
