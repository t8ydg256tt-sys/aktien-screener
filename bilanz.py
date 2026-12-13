"""Trefferbilanz: Was wurde aus den Signalen, die das Tool wirklich ausgegeben hat?"""
import hashlib
import json

import numpy as np
import pandas as pd

import analyse as an

HORIZONTE = {"1 Monat": 21, "3 Monate": 63}
MIN_WOCHEN = 12
ALTE_NAMEN = {"Kaufkandidat": an.KAUF}


REGELWERK = 2  # erhöhen, wenn sich die Berechnung der Punktzahl oder der Signale ändert


def regelstand(cfg: dict) -> str:
    """Kennung der Regeln, nach denen ein Signal entstand. Ändert sich mit Gewichten, Kennzahlen und Schwellen."""
    wirksam = {k: cfg.get(k) for k in ("schwelle_kauf", "schwelle_meiden", "tage_vor_quartalszahlen", "marktfilter_blockiert",
                                       "gewicht_handel_risiko", "gewicht_elliott")}
    return hashlib.sha256(json.dumps([REGELWERK, an.GRUPPEN, an.KENNZAHLEN, wirksam], sort_keys=True).encode()).hexdigest()[:8]


def lies(pfad) -> pd.DataFrame:
    v = pd.read_csv(pfad, dtype={"datum": str})
    v["signal"] = v["signal"].replace(ALTE_NAMEN)
    v["regeln"] = v["regeln"].fillna("") if "regeln" in v else ""
    v["tag"] = pd.to_datetime(v["datum"], format="%d.%m.%Y")
    return v.sort_values("tag", kind="stable")


def wechsel(v: pd.DataFrame) -> dict[str, dict]:
    """Je Aktie: seit wann das aktuelle Signal gilt, welches davor galt und ob neue Regeln der Anlass waren."""
    out = {}
    for x, g in v.groupby("ticker"):
        s, tage, r = g.signal.tolist(), g.datum.tolist(), g.regeln.tolist()
        i = len(s) - 1
        while i > 0 and s[i - 1] == s[-1]:
            i -= 1
        out[x] = dict(seit=tage[i], vorher=s[i - 1] if i > 0 else None, durch_regeln=i > 0 and r[i - 1] != r[i])
    return out


def werte_aus(v: pd.DataFrame, kurse_eur: pd.DataFrame, etf: pd.Series) -> dict:
    """Rendite in Euro je Signal, Kauf zum Schlusskurs des Folgetags, verglichen mit dem ETF.

    Pro Aktie und Kalenderwoche zählt nur das erste Signal, sonst würden häufige Starts
    dieselbe Bewegung mehrfach zählen. Signale nach früheren Regeln zählen nicht mit.
    """
    frueher, v = v[v.regeln != v.regeln.iloc[-1]], v[v.regeln == v.regeln.iloc[-1]]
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
    return dict(seit=v.tag.min().strftime("%d.%m.%Y") if len(v) else None, wochen=int(v.woche.nunique()), min_wochen=MIN_WOCHEN, gruppen=gruppen,
                frueher=dict(seit=frueher.datum.iloc[0], bis=frueher.datum.iloc[-1]) if len(frueher) else None)
