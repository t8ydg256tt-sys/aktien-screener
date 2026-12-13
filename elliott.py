"""Elliott-Wellen: sucht nach festen Regeln Wellenmuster in den Kursen und prüft, ob sie etwas vorhersagen.

Elliott-Zählungen sind sonst Auslegungssache. Hier gilt immer dieselbe Regel: Wendepunkte zählen erst,
wenn der Kurs deutlich gedreht hat, und die drei Grundregeln müssen erfüllt sein (Welle 2 unterschreitet
nicht den Start, Welle 3 ist nicht die kürzeste, Welle 4 überschneidet Welle 1 nicht).
"""
import math

import numpy as np
import pandas as pd

from faktoren import MIN_JAHRE, MIN_T, bewerte

UMKEHR = 1.5                  # Drehung in üblichen Monatsschwankungen, ab der ein Wendepunkt zählt
UMKEHR_MIN, UMKEHR_MAX = 0.06, 0.35
HORIZONT, ABSTAND = 63, 21    # geprüft werden die 3 Monate danach, jeden Monat ein Termin
MIN_VORTEIL = 0.01            # vorab festgelegt: steigende minus fallende Muster in 3 Monaten
# Anzahl der Wendepunkte -> (Name, erwartete Richtung im Verhältnis zum Impuls)
LAGEN = {9: ("Korrektur beendet", 1), 6: ("Fünf Wellen beendet", -1), 5: ("Welle 5", 1), 4: ("Welle 4", -1), 3: ("Welle 3", 1)}


def deute(p: list[tuple[int, float, int]]) -> dict | None:
    """Deutet die letzten Wendepunkte (Tag, Kurs, +1 Hoch/-1 Tief). Das längste passende Muster gilt."""
    for n, (_, richtung) in LAGEN.items():
        if len(p) < n:
            continue
        s = -p[-n][2]  # +1: Impuls nach oben, -1: nach unten (an der Null gespiegelt)
        q = [s * x[1] for x in p[-n:]]
        w1 = q[1] - q[0]
        if not q[2] > q[0] or n == 3 and not 0.382 <= (q[1] - q[2]) / w1 <= 0.786:
            continue
        if n >= 4 and not q[3] > q[1] or n >= 5 and not q[4] > q[1]:
            continue
        if n >= 6 and (not q[5] > q[3] or q[3] - q[2] < min(w1, q[5] - q[4])):
            continue
        if n == 9 and not (q[7] < q[5] and q[0] < q[8] < q[6]):
            continue
        ziel, grenze = {3: lambda: (q[2] + 1.618 * w1, q[0]), 4: lambda: (q[3] - 0.382 * (q[3] - q[2]), q[1]),
                        5: lambda: (q[4] + w1, q[1]), 6: lambda: (q[5] - 0.382 * (q[5] - q[0]), q[5]),
                        9: lambda: (q[5], q[8])}[n]()
        return dict(n=n, impuls=s, richtung=richtung * s, ziel=ziel * s, grenze=grenze * s)
    return None


def zaehle(kurse: np.ndarray, schwelle: np.ndarray) -> tuple[np.ndarray, list, dict | None]:
    """Läuft Tag für Tag durch die Kurse. Liefert die Lage je Tag (impuls * Anzahl Wendepunkte, 0 = keine),
    alle Wendepunkte und die heutige Deutung. Jeder Tag kennt nur die Kurse bis dahin."""
    lage, p, d = np.zeros(len(kurse), dtype=np.int8), [], None
    hoch = tief = None
    for i, (k, u) in enumerate(zip(kurse.tolist(), schwelle.tolist())):
        if k != k or u != u:
            continue
        if hoch is None:
            hoch = tief = (i, k)
        lauf = -p[-1][2] if p else 0  # Richtung der laufenden Bewegung
        if lauf >= 0 and k > hoch[1]:
            hoch = (i, k)
        if lauf <= 0 and k < tief[1]:
            tief = (i, k)
        neu = None
        if lauf >= 0 and k <= hoch[1] * (1 - u):
            neu, tief = (*hoch, 1), (i, k)
        elif lauf <= 0 and k >= tief[1] * (1 + u):
            neu, hoch = (*tief, -1), (i, k)
        if neu:
            p.append(neu)
            d = deute(p)
        # Die Zählung ist hinfällig, sobald der Kurs ihre Grenze verletzt
        if d and (k - d["grenze"]) * d["richtung"] * (-1 if d["n"] == 4 else 1) < 0:
            d = None
        lage[i] = d["impuls"] * d["n"] if d else 0
    return lage, p, d


def schwellen(close: pd.DataFrame) -> pd.DataFrame:
    tag = close.pct_change(fill_method=None).rolling(126, min_periods=60).std()
    return (UMKEHR * tag * math.sqrt(21)).clip(UMKEHR_MIN, UMKEHR_MAX)


def pruefe(close: pd.DataFrame, lagen: pd.DataFrame) -> dict:
    """Wie liefen die Aktien in den 3 Monaten nach jeder Lage, verglichen mit allen Aktien desselben Tages?"""
    tage = np.arange(252, len(close) - HORIZONT, ABSTAND)
    danach = close.shift(-HORIZONT).iloc[tage] / close.iloc[tage] - 1
    mehr, l = danach.sub(danach.mean(axis=1), axis=0), lagen.iloc[tage]
    erwartet = l.apply(lambda s: s.map(lambda c: int(math.copysign(1, c)) * LAGEN[abs(c)][1] if c else 0))
    fach, out = HORIZONT / ABSTAND, {}
    auf, ab = mehr.where(erwartet == 1).mean(axis=1), mehr.where(erwartet == -1).mean(axis=1)
    out["gesamt"] = bewerte(auf - ab, fach, MIN_VORTEIL)
    for c in [s * n for s in (1, -1) for n in (3, 4, 5, 6, 9)]:
        m = (l == c) & danach.notna()
        soll = int(math.copysign(1, c)) * LAGEN[abs(c)][1]  # nutzbar nur, wenn es wie von der Theorie erwartet lief
        if e := bewerte(mehr.where(m).mean(axis=1) * soll, fach, MIN_VORTEIL):
            out[str(c)] = e | dict(vorteil=e["vorteil"] * soll, soll=soll, n=int(m.to_numpy().sum()), gestiegen=float((danach.where(m).stack() > 0).mean()))
    out["alle_gestiegen"] = float((danach.stack() > 0).mean())
    return out


def werte_aus(close: pd.DataFrame, speicher=lambda name, rechne: rechne()) -> dict:
    u = schwellen(close)
    ab = {}

    def rechne(x, kurse, schwelle):
        return zaehle(kurse[x].to_numpy(), schwelle[x].to_numpy())

    def test():
        lagen = pd.DataFrame({x: rechne(x, close, u)[0] for x in close}, index=close.index)
        return pruefe(close, lagen)

    for x in close:
        _, p, d = rechne(x, close.iloc[-1500:], u.iloc[-1500:])
        if d:
            ab[x] = dict(lage=d["n"], impuls=d["impuls"], richtung=d["richtung"], grenze=d["grenze"],
                         ziel=d["ziel"] if d["ziel"] > 0 else None,
                         # Abstand in Handelstagen vom letzten Kurs, damit das Dashboard die Punkte einzeichnen kann
                         punkte=[[len(close.iloc[-1500:]) - 1 - i, float(k)] for i, k, _ in p[-d["n"]:]])
    return dict(aktien=ab, pruefung=speicher("elliott", test))
