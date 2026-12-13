"""Wochenschwankungen: Was ist für eine Aktie üblich, und was geschah nach ungewöhnlich starken Wochen?"""
import math

import numpy as np
import pandas as pd

WOCHEN = 156        # drei Jahre als Maßstab für "üblich"
MIN_WOCHEN = 52
STARK = 0.90        # stärker als 90 % der eigenen Wochen gilt als ungewöhnlich
# Vorab festgelegt: Ein Muster gilt nur als nutzbar, wenn es die Kosten für Kauf und Verkauf
# übersteigt, klar über Zufall liegt und in den meisten Jahren auftrat.
MIN_VORTEIL, MIN_T, MIN_JAHRE = 0.004, 3.0, 0.6


def renditen(close: pd.DataFrame) -> pd.DataFrame:
    """Veränderung von Freitag zu Freitag. Die angebrochene Woche zählt nicht mit."""
    w = close.resample("W-FRI").last()
    if close.index[-1] < w.index[-1]:
        w = w.iloc[:-1]
    return w.pct_change(fill_method=None)


def pruefe(r: pd.DataFrame) -> dict:
    """Folgewoche nach starken Wochen, verglichen mit allen Aktien derselben Woche.

    Die Grenze für "stark" stammt nur aus den Wochen davor. Der t-Wert zählt Wochen statt
    Einzelfälle, weil sich Aktien gemeinsam bewegen.
    """
    grenze = r.abs().rolling(WOCHEN, min_periods=MIN_WOCHEN).quantile(STARK).shift(1)
    danach = r.shift(-1)
    bekannt = grenze.notna() & r.notna() & danach.notna()
    mehr = danach.sub(danach.where(bekannt).mean(axis=1), axis=0)
    alle = danach.where(bekannt).stack()
    out = dict(alle_gestiegen=float((alle > 0).mean()) if len(alle) else None)
    for name, v in (("gefallen", -1), ("gestiegen", 1)):
        fall = bekannt & (r * v >= grenze)
        n = int(fall.to_numpy().sum())
        je_woche = mehr.where(fall).mean(axis=1).dropna()
        if n < 100 or len(je_woche) < 52:
            continue
        m = float(je_woche.mean())
        t = m / (float(je_woche.std()) / math.sqrt(len(je_woche)))
        jahre = je_woche.groupby(je_woche.index.year).mean()
        gleich = int((np.sign(jahre) == np.sign(m)).sum())
        out[name] = dict(n=n, wochen=len(je_woche), danach_gestiegen=float((danach.where(fall).stack() > 0).mean()),
                         vorteil=m, t_wert=float(t), jahre=len(jahre), jahre_gleich=gleich,
                         nutzbar=bool(abs(m) >= MIN_VORTEIL and abs(t) >= MIN_T and gleich >= MIN_JAHRE * len(jahre)))
    return out


def werte_aus(close: pd.DataFrame, speicher=lambda name, rechne: rechne()) -> dict:
    """{'tage': letzte 52 Freitage, 'pruefung': ..., 'aktien': {Kürzel: Kennzahlen}}"""
    r = renditen(close)
    aktien = {}
    for x in r:
        s = r[x].iloc[-WOCHEN:].dropna()
        if len(s) < MIN_WOCHEN or math.isnan(r[x].iloc[-1]):
            continue
        ueblich, stark, letzte = float(s.abs().median()), float(s.abs().quantile(STARK)), float(s.iloc[-1])
        aktien[x] = dict(
            ueblich=ueblich, stark=stark, letzte=letzte, wochen=len(s), plus=float((s > 0).mean()),
            beste=float(s.max()), beste_am=s.idxmax().strftime("%d.%m.%Y"),
            schlechteste=float(s.min()), schlechteste_am=s.idxmin().strftime("%d.%m.%Y"),
            zuletzt=float(s.iloc[-13:].abs().median()), auffaellig=bool(abs(letzte) >= stark),
            verlauf=[None if math.isnan(v) else round(float(v), 4) for v in r[x].iloc[-52:]])
    return dict(tage=[d.strftime("%d.%m.%Y") for d in r.index[-52:]], aktien=aktien,
                pruefung=speicher("wochen", lambda: pruefe(r)))
