"""Marktfaktoren der Punktzahl: Schwankung, Handelsumsatz und Kaufdruck im Volumen, samt Prüfung an alten Kursen."""
import math

import numpy as np
import pandas as pd

NAMEN = {"ruhe": "Geringe Schwankung", "handel": "Hoher Handelsumsatz", "kaufdruck": "Mehr Volumen an steigenden Tagen"}
MONAT = 21
# Vorab festgelegt: So viel muss ein Faktor je Monat bringen, klar über Zufall und in den meisten Jahren.
MIN_VORTEIL, MIN_T, MIN_JAHRE = 0.001, 3.0, 0.6


def tabelle(close: pd.DataFrame, volumen: pd.DataFrame, je_euro: pd.Series) -> dict[str, pd.DataFrame]:
    """Rohwerte je Tag und Aktie, höher ist besser. Nutzt an jedem Tag nur Daten bis zu diesem Tag.

    Für ältere Umsätze gilt der heutige Wechselkurs: Die Umsätze der Aktien unterscheiden sich um
    ein Vielfaches mehr als die Wechselkurse über die Jahre.
    """
    r = close.pct_change(fill_method=None)
    v = volumen.where(volumen > 0)
    auf = v.where(r > 0, 0.0).where(v.notna() & r.notna())
    return dict(
        ruhe=-r.rolling(126, min_periods=100).std() * math.sqrt(252),
        handel=(close * v / je_euro).rolling(20, min_periods=15).median(),
        kaufdruck=auf.rolling(60, min_periods=45).sum() / v.where(r.notna()).rolling(60, min_periods=45).sum())


def raenge(t: dict[str, pd.DataFrame], tag=-1) -> pd.DataFrame:
    """Prozentränge (0-100) eines Tages, eine Spalte je Faktor."""
    return pd.DataFrame({n: d.iloc[tag].rank(pct=True) * 100 for n, d in t.items()})


def bewerte(je_termin: pd.Series, ueberlappung: int, min_vorteil: float) -> dict | None:
    """Mittelwert, t-Wert und Beständigkeit einer Reihe von Vorsprüngen (ein Wert je Termin)."""
    s = je_termin.dropna()
    if len(s) < 36 or not s.std() > 0:
        return None
    m = float(s.mean())
    t = m / (float(s.std()) / math.sqrt(len(s) / ueberlappung))
    jahre = s.groupby(s.index.year).mean()
    gleich = int((np.sign(jahre) == np.sign(m)).sum())
    halb = len(s) // 2
    return dict(vorteil=m, t_wert=float(t), jahre=len(jahre), jahre_gleich=gleich, termine=len(s),
                haelften=[float(s.iloc[:halb].mean()), float(s.iloc[halb:].mean())],
                nutzbar=bool(m >= min_vorteil and t >= MIN_T and gleich >= MIN_JAHRE * len(jahre)))


def pruefe(close: pd.DataFrame, t: dict[str, pd.DataFrame]) -> dict:
    """Bestes Drittel je Faktor gegen alle Aktien im Folgemonat. Je Monat ein Termin, ohne Überschneidung."""
    tage = np.arange(252, len(close) - MONAT, MONAT)
    danach = close.shift(-MONAT).iloc[tage] / close.iloc[tage] - 1
    pr = {n: d.iloc[tage].rank(axis=1, pct=True) for n, d in t.items()}
    pr["zusammen"] = (sum(pr.values()) / len(pr)).rank(axis=1, pct=True)
    out = {}
    for n, p in pr.items():
        da = p.notna() & danach.notna()
        genug = da.sum(axis=1) >= 30
        mehr = danach.where(da & (p > 2 / 3)).mean(axis=1) - danach.where(da).mean(axis=1)
        if e := bewerte(mehr[genug], 1, MIN_VORTEIL):
            unruhe = lambda m: float(danach.where(m).mean(axis=1)[genug].std() * math.sqrt(12))
            out[n] = e | dict(schwankung=unruhe(da & (p > 2 / 3)), schwankung_alle=unruhe(da))
    return out
