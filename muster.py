"""Wiederkehrende Muster einzelner Werte: im Wochen-, Monats- und Jahresverlauf."""
import math

import numpy as np
import pandas as pd

# Vorab festgelegt: auffällig ist ein Muster nur klar über dem Zufall und in den meisten Jahren.
MIN_T, MIN_JAHRE = 3.0, 0.6
MIN_FAELLE = dict(woche=150, monat=48, jahr=8)
# Kauf und Verkauf kosten zusammen ungefähr so viel, kleinere Muster lassen sich nicht nutzen
KOSTEN = 0.004


def zufall_tiefststand(n: int) -> list[float]:
    """Chance je Tag, dass ein rein zufälliger Kurs von n Tagen dort am tiefsten steht.

    Der erste und der letzte Tag sind von Natur aus am häufigsten das Tief, ganz ohne Muster.
    """
    u = [math.comb(2 * k, k) / 4 ** k for k in range(n)]
    return [u[k] * u[n - 1 - k] for k in range(n)]


def _noten(werte: np.ndarray, jahr: np.ndarray) -> dict:
    """Mittel, t-Wert und Anteil der Jahre mit gleicher Richtung."""
    m, sd = float(werte.mean()), float(werte.std(ddof=1))
    je_jahr = pd.Series(werte).groupby(jahr).mean()
    gleich = int((np.sign(je_jahr) == np.sign(m)).sum())
    t = m / (sd / math.sqrt(len(werte))) if sd > 0 else 0.0
    return dict(abstand=m, t_wert=t, jahre_gleich=gleich, jahre=len(je_jahr),
                auffaellig=bool(abs(t) >= MIN_T and gleich >= MIN_JAHRE * len(je_jahr)), nutzbar=False)


def _lage(gruppen: list[np.ndarray], jahr: np.ndarray, teile: int, drift: float) -> list[dict]:
    """Wie hoch steht der Kurs in jedem Teil des Zeitraums gegenüber dem Durchschnitt des Zeitraums?

    'drift' ist der übliche Anstieg je Tag. Ohne diesen Abzug wäre bei steigenden Werten immer der Anfang günstig.
    """
    abstand, tief, erwartet = np.empty((len(gruppen), teile)), np.zeros(teile), np.zeros(teile)
    for i, g in enumerate(gruppen):
        n = len(g)
        rein = g - drift * np.arange(n)
        teil = np.arange(n) * teile // n
        abstand[i] = [rein[teil == j].mean() for j in range(teile)] - rein.mean()
        tief[teil[int(np.argmin(g))]] += 1
        erwartet += np.bincount(teil, weights=zufall_tiefststand(n), minlength=teile)
    out = [_noten(abstand[:, j], jahr) | dict(tief=float(tief[j] / len(gruppen)), tief_zufall=float(erwartet[j] / len(gruppen)))
           for j in range(teile)]
    # Nutzbar wäre nur der Weg vom günstigsten zum teuersten Teil, und nur in dieser Reihenfolge
    mittel = [x["abstand"] for x in out]
    spanne = max(mittel) - min(mittel)
    for x in out:
        x["nutzbar"] = x["auffaellig"] and spanne >= KOSTEN
    return out


def werte_aus(close: pd.Series) -> dict:
    """Schlusskurse eines Werts (ohne aufgefüllte Lücken) -> Muster je Zeitraum, leer bei zu wenig Daten."""
    c = np.log(close.dropna())
    c = c[c.index.dayofweek < 5]
    if len(c) < 260:
        return {}
    drift = float(c.diff().mean())
    out = dict(von=int(c.index[0].year), bis=int(c.index[-1].year))

    iso = c.index.isocalendar()
    wochen = [(g.index[0].year, g.to_numpy()) for _, g in c.groupby([iso.year.to_numpy(), iso.week.to_numpy()]) if len(g) == 5]
    if len(wochen) >= MIN_FAELLE["woche"]:
        out["woche"] = _lage([g for _, g in wochen], np.array([j for j, _ in wochen]), 5, drift)
        out["wochen"] = len(wochen)

    periode = c.index.to_period("M")
    # Angebrochene Monate am Anfang und Ende zählen nicht mit
    monate = [(p.year, g.to_numpy()) for p, g in c.groupby(periode) if len(g) >= 18 and periode[0] < p < periode[-1]]
    if len(monate) >= MIN_FAELLE["monat"]:
        out["monat"] = _lage([g for _, g in monate], np.array([j for j, _ in monate]), 3, drift)
        out["monate"] = len(monate)

    letzte = c.groupby(periode).last()
    r = letzte.diff().iloc[1:-1]
    r = r[np.diff(letzte.index.asi8)[:len(r)] == 1]
    jahr = []
    for m in range(1, 13):
        x = r[r.index.month == m]
        if len(x) < MIN_FAELLE["jahr"]:
            return out
        n = _noten((x - r.mean()).to_numpy(), x.index.year.to_numpy())
        n["nutzbar"] = n["auffaellig"] and abs(n["abstand"]) >= KOSTEN
        jahr.append(n | dict(mittel=float(np.exp(x.mean()) - 1), plus=int((x > 0).sum())))
    out["jahr"] = jahr
    return out
