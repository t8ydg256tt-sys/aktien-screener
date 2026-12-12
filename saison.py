"""Saisonkalender: wiederkehrende Kursfenster je Aktie, mit Stop-Loss und ehrlicher Prüfung.

Suche:   Für jede Aktie das auffälligste steigende und fallende Fenster, das in den
         nächsten 8 Wochen beginnt und in mindestens 75 % der Vorjahre aufging.
Prüfung: Dieselbe Suche wird für vergangene Stichtage nur mit damals bekannten Jahren
         wiederholt. Gemessen wird, was danach wirklich geschah. Das ist nötig, weil bei
         tausenden durchsuchten Fenstern immer einige rein zufällig gut aussehen.
"""
import math
from functools import lru_cache

import numpy as np
import pandas as pd

VORLAUF = range(0, 57, 7)     # Beginn in 0 bis 56 Kalendertagen
DAUER = (14, 30, 60, 90)      # Kalendertage
JAHRE = 20
MIN_JAHRE = 10
MIN_QUOTE = 0.75
STOP_QUANTIL = 0.80           # Stop so weit, dass 80 % der erfolgreichen Vorjahre ihn überlebt hätten
STOP_GRENZEN = (0.03, 0.25)
STUFEN = ((0.75, 0.80), (0.80, 0.90), (0.90, 1.01))
MIN_FAELLE = 100
MIN_T = 1.7


class Kurse:
    def __init__(self, close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame):
        self.index, self.namen = close.index, list(close.columns)
        self.c, self.h, self.l = (d.to_numpy(dtype=float) for d in (close, high, low))

    def pos(self, tag: pd.Timestamp) -> int:
        """Zeile des letzten Handelstags bis einschließlich 'tag', -1 falls davor keine Daten."""
        return int(self.index.searchsorted(tag, side="right")) - 1


def renditen(k: Kurse, stichtag: pd.Timestamp, jahre) -> np.ndarray:
    """Renditen [Jahr, Vorlauf, Dauer, Aktie] der Fenster, um k Jahre zurückversetzt."""
    out = np.full((len(jahre), len(VORLAUF), len(DAUER), len(k.namen)), np.nan)
    for i, j in enumerate(jahre):
        for a, o in enumerate(VORLAUF):
            start = stichtag + pd.Timedelta(days=o) - pd.DateOffset(years=j)
            s = k.pos(start)
            if s < 0:
                continue
            for b, d in enumerate(DAUER):
                ende = start + pd.Timedelta(days=d)
                if ende <= k.index[-1]:
                    out[i, a, b] = k.c[k.pos(ende)] / k.c[s] - 1
    return out


def suche(r: np.ndarray) -> list[tuple]:
    """Bestes Fenster je Aktie und Richtung: (Aktie, Richtung, Vorlauf, Dauer, Treffer, Jahre)."""
    n = (~np.isnan(r)).sum(axis=0)
    mittel = np.nansum(r, axis=0) / np.maximum(n, 1)
    funde = []
    for richtung in (1, -1):
        treffer = (r * richtung > 0).sum(axis=0)
        gut = (n >= MIN_JAHRE) & (treffer >= MIN_QUOTE * n) & (mittel * richtung > 0)
        # Treffer gestaucht (+2/+4), damit 10 von 10 nicht automatisch 19 von 20 schlägt
        rang = np.where(gut, (treffer + 2) / (n + 4) + np.clip(np.abs(mittel), 0, 0.5) / 1000, -1)
        flach = rang.reshape(-1, r.shape[-1])
        best = flach.argmax(axis=0)
        for x in np.flatnonzero(flach.max(axis=0) > 0):
            a, b = np.unravel_index(best[x], rang.shape[:2])
            funde.append((int(x), richtung, int(a), int(b), int(treffer[a, b, x]), int(n[a, b, x])))
    return funde


@lru_cache(maxsize=200_000)
def _fenster(k: Kurse, stichtag, j, a, b) -> tuple[int, int]:
    start = stichtag + pd.Timedelta(days=VORLAUF[a]) - pd.DateOffset(years=j)
    return k.pos(start), k.pos(start + pd.Timedelta(days=DAUER[b]))


def stop_abstand(k: Kurse, stichtag, x: int, richtung: int, a: int, b: int, r_jahre: np.ndarray) -> float:
    """Wie weit lief der Kurs in erfolgreichen Vorjahren zwischendurch gegen die Position?"""
    gegen = []
    for i, r in enumerate(r_jahre):
        if not r * richtung > 0:
            continue
        s, e = _fenster(k, stichtag, i + 1, a, b)
        basis = k.c[s, x]
        if richtung > 0:
            gegen.append(1 - np.fmin.reduce(k.l[s + 1:e + 1, x], initial=basis) / basis)
        else:
            gegen.append(np.fmax.reduce(k.h[s + 1:e + 1, x], initial=basis) / basis - 1)
    return float(np.clip(np.quantile(gegen, STOP_QUANTIL), *STOP_GRENZEN))


def mit_stop(k: Kurse, s: int, e: int, x: int, richtung: int, abstand: float) -> tuple[float, bool]:
    """Ergebnis der Position (positiv = Gewinn) und ob der Stop ausgelöst wurde."""
    basis = k.c[s, x]
    stop = basis * (1 - richtung * abstand)
    if richtung > 0:
        tage = np.flatnonzero(k.l[s + 1:e + 1, x] <= stop)
    else:
        tage = np.flatnonzero(k.h[s + 1:e + 1, x] >= stop)
    if not len(tage):
        return float((k.c[e, x] / basis - 1) * richtung), False
    t = s + 1 + tage[0]
    # Eröffnet der Kurs jenseits des Stops, gibt es den Stop-Kurs nicht mehr
    aus = np.fmin(stop, k.h[t, x]) if richtung > 0 else np.fmax(stop, k.l[t, x])
    return float((aus / basis - 1) * richtung), True


def pruefe(k: Kurse) -> pd.DataFrame:
    """Alle Funde vergangener Stichtage mit dem, was danach geschah."""
    zeilen = []
    spaetester = k.index[-1] - pd.Timedelta(days=max(VORLAUF) + max(DAUER))
    stichtag = k.index[0] + pd.DateOffset(years=MIN_JAHRE) + pd.Timedelta(days=7)
    while stichtag <= spaetester:
        alle = renditen(k, stichtag, range(0, JAHRE + 1))
        echt, vorher = alle[0], alle[1:]
        for x, ri, a, b, treffer, n in suche(vorher):
            r = echt[a, b, x]
            if np.isnan(r):
                continue
            ab = stop_abstand(k, stichtag, x, ri, a, b, vorher[:, a, b, x])
            s, e = _fenster(k, stichtag, 0, a, b)
            erg, aus = mit_stop(k, s, e, x, ri, ab)
            # Vergleich: alle Aktien der Watchlist im selben Fenster
            andere = echt[a, b][~np.isnan(echt[a, b])]
            zeilen.append((stichtag.year, ri, treffer / n, r * ri > 0, r * ri, erg, aus,
                           float((andere * ri > 0).mean()), float(andere.mean() * ri)))
        stichtag += pd.Timedelta(days=28)
    return pd.DataFrame(zeilen, columns=["jahr", "richtung", "quote", "treffer", "rendite", "rendite_stop",
                                         "ausgestoppt", "treffer_alle", "rendite_alle"])


def bewerte(t: pd.DataFrame) -> dict:
    je_jahr = t.groupby("jahr")[["treffer", "treffer_alle"]].mean()
    d = je_jahr.treffer - je_jahr.treffer_alle
    t_wert = float(d.mean() / (d.std() / math.sqrt(len(d)))) if len(d) > 2 and d.std() > 0 else 0.0
    return dict(
        faelle=len(t), von=int(t.jahr.min()), bis=int(t.jahr.max()), jahre=len(d), jahre_besser=int((d > 0).sum()),
        versprochen=float(t.quote.mean()), eingetreten=float(t.treffer.mean()), alle=float(t.treffer_alle.mean()),
        rendite=float(t.rendite.mean()), rendite_stop=float(t.rendite_stop.mean()), rendite_alle=float(t.rendite_alle.mean()),
        ausgestoppt=float(t.ausgestoppt.mean()), t_wert=t_wert,
        bestaetigt=bool(t_wert >= MIN_T and (d > 0).mean() >= 0.6),
        stufen=[dict(von=lo, bis=min(hi, 1.0), n=len(s), eingetreten=float(s.treffer.mean()))
                for lo, hi in STUFEN if len(s := t[(t.quote >= lo) & (t.quote < hi)]) >= MIN_FAELLE])


def kalender(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame,
             speicher=lambda name, rechne: rechne()) -> dict:
    k = Kurse(close, high, low)
    pruefung = speicher("saison", lambda: {("steigt" if ri > 0 else "fällt"): bewerte(g)
                                           for ri, g in pruefe(k).groupby("richtung")})
    heute = k.index[-1]
    r = renditen(k, heute, range(1, JAHRE + 1))
    ereignisse = []
    for x, ri, a, b, treffer, n in suche(r):
        name = "steigt" if ri > 0 else "fällt"
        p = pruefung.get(name)
        if p is None or np.isnan(k.c[-1, x]):
            continue
        quote = treffer / n
        wahr = next((s["eingetreten"] for s in p["stufen"] if quote >= s["von"] and (quote < s["bis"] or s["bis"] == 1.0)), p["eingetreten"])
        rr = r[:, a, b, x]
        ab = stop_abstand(k, heute, x, ri, a, b, rr)
        start = heute + pd.Timedelta(days=VORLAUF[a])
        ereignisse.append(dict(
            ticker=k.namen[x], richtung=name, start=start.strftime("%Y-%m-%d"),
            ende=(start + pd.Timedelta(days=DAUER[b])).strftime("%Y-%m-%d"), treffer=treffer, jahre=n, quote=quote,
            wahrscheinlich=wahr, mittel=float(np.nanmean(rr)), stop_abstand=ab,
            stop=float(k.c[-1, x] * (1 - ri * ab)),
            verlauf=[[start.year - j - 1, float(v)] for j, v in enumerate(rr) if not np.isnan(v)]))
    ereignisse.sort(key=lambda e: (-e["wahrscheinlich"], -e["quote"], e["start"]))
    return dict(ereignisse=ereignisse, pruefung=pruefung)
