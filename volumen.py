"""Handelsvolumen: Wie leicht ist eine Aktie handelbar, und wird sie gerade ungewöhnlich viel gehandelt?"""
import math

import pandas as pd

TAGE, WOCHE, VERGLEICH = 20, 5, 60
AUFFAELLIG = 2.0  # so viel Mal mehr Stücke als üblich gelten als auffällig


def werte_aus(close: pd.Series, volumen: pd.Series, je_euro: float) -> dict | None:
    """Üblicher Tagesumsatz in Euro und Stückzahl der letzten 5 Handelstage im Vergleich zu den 60 davor.

    Mediane, damit einzelne Tage (Verfallstage, unvollständiger heutiger Tag) wenig ausmachen.
    """
    d = pd.DataFrame({"c": close, "v": volumen}).dropna()
    if len(d) < TAGE or not d.v.iloc[-TAGE:].any() or not (je_euro and math.isfinite(je_euro)):
        return None
    umsatz = float((d.c * d.v).iloc[-TAGE:].median() / je_euro)
    vorher = d.v.iloc[-(WOCHE + VERGLEICH):-WOCHE]
    ueblich = float(vorher.median()) if len(vorher) == VERGLEICH else 0.0
    faktor = float(d.v.iloc[-WOCHE:].mean() / ueblich) if ueblich > 0 else None
    return dict(umsatz=umsatz, faktor=faktor, auffaellig=faktor is not None and faktor >= AUFFAELLIG)
