"""Prüft mit den gesammelten Firmenzahlen, ob Aktien mit hoher Punktzahl danach wirklich besser liefen.

Die Punktzahl wird für jede vergangene Woche nach den heutigen Regeln neu berechnet, aber nur aus den
Firmenzahlen und Kursen, die damals bekannt waren. So beginnt die Prüfung nach einer Regeländerung nicht von vorn.
"""
import numpy as np
import pandas as pd

import analyse as an
import faktoren

# Zeitraum -> (Handelstage, vorab festgelegter Mindestvorsprung, Überschneidung in Wochen)
HORIZONTE = {"1 Monat": (21, 0.001, 4.2), "3 Monate": (63, 0.003, 12.6)}
NOETIG = 36                 # Wochen mit Ergebnis, vorher kein Urteil
MAX_ALTER = pd.Timedelta(days=45)
MIN_AKTIEN = 100


def stand_am(verlauf: pd.DataFrame, tag: pd.Timestamp) -> pd.DataFrame:
    """Je Aktie die letzten Firmenzahlen, die an diesem Tag bekannt und nicht veraltet waren."""
    v = verlauf[(verlauf.datum <= tag) & (verlauf.datum > tag - MAX_ALTER)]
    return v.drop_duplicates("ticker", keep="last").set_index("ticker")


def pruefe(verlauf: pd.DataFrame, kurse_eur: pd.DataFrame, marktfaktoren: dict[str, pd.DataFrame], gruppe: str, gewicht: float) -> dict:
    v = verlauf.assign(datum=pd.to_datetime(verlauf.datum)).sort_values("datum", kind="stable")
    v = v[v.ticker.isin(kurse_eur.columns)]
    if v.empty:
        return dict(seit=None, zeitraeume={})
    n, k = len(kurse_eur), kurse_eur
    index = next(iter(marktfaktoren.values())).index
    mehr = {h: {} for h in HORIZONTE}
    for tag in pd.date_range(v.datum.iloc[0], k.index[-1], freq="W-FRI"):
        ein = k.index.searchsorted(tag, side="right")  # Kauf zum Schlusskurs des nächsten Handelstags
        if ein + HORIZONTE["1 Monat"][0] >= n:
            break
        s = stand_am(v, tag)
        if len(s) < MIN_AKTIEN:
            continue
        roh = pd.DataFrame({x: an.kennzahlen(z) for x, z in s.to_dict("index").items()}).T
        rang = faktoren.raenge(marktfaktoren, index.searchsorted(tag, side="right") - 1).reindex(roh.index)
        zusatz = {gruppe: (rang.mean(axis=1).where(rang.notna().sum(axis=1) >= 2), gewicht)}
        score = an.fundamental(roh, s.sector.fillna("Unbekannt"), zusatz)["score"]
        for h, (tage, _, _) in HORIZONTE.items():
            if ein + tage >= n:
                continue
            r = (k.iloc[ein + tage] / k.iloc[ein] - 1).reindex(score.index)
            da = score.notna() & r.notna()
            if da.sum() >= MIN_AKTIEN:
                mehr[h][tag] = float(r[da & (score.where(da).rank(pct=True) > 2 / 3)].mean() - r[da].mean())
    out = {}
    for h, (tage, mindest, fach) in HORIZONTE.items():
        s = pd.Series(mehr[h], dtype=float, index=pd.DatetimeIndex(list(mehr[h])))
        fertig = v.datum.iloc[0] + pd.Timedelta(weeks=NOETIG + tage / 5 + 1)
        out[h] = dict(wochen=len(s), noetig=NOETIG, vorteil=float(s.mean()) if len(s) else None,
                      fruehestens=fertig.strftime("%m.%Y"), urteil=faktoren.bewerte(s, fach, mindest) if len(s) >= NOETIG else None)
    return dict(seit=v.datum.iloc[0].strftime("%d.%m.%Y"), zeitraeume=out)
