"""Kennzahlen, Punktzahlen, Signale und Backtest. Kein Netzwerkzugriff."""
import math
from datetime import date

import numpy as np
import pandas as pd

KAUF, WARTEN, HALTEN, MEIDEN, KEINE = (
    "Kriterien erfüllt", "Abwarten", "Halten", "Meiden", "Keine Daten")


# ---------- Technik ----------

def technik(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Technik-Punktzahl (0-100) für jeden Tag und jede Aktie.

    Nutzt an jedem Tag nur Kurse bis zu diesem Tag und wird deshalb
    unverändert für Live-Signale und Backtest verwendet.
    """
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    # 12-Monats-Momentum ohne den letzten Monat (kurzfristige Umkehr ausblenden)
    mom12 = close.shift(21) / close.shift(252) - 1
    mom6 = close / close.shift(126) - 1
    vola = close.pct_change(fill_method=None).rolling(126).std() * math.sqrt(252)

    trend = 40.0 * (close > sma200) + 30.0 * (sma50 > sma200) + 30.0 * (sma200 > sma200.shift(21))
    momentum = (0.6 * mom12.rank(axis=1, pct=True) + 0.4 * mom6.rank(axis=1, pct=True)) * 100
    ruhe = vola.rank(axis=1, pct=True, ascending=False) * 100
    score = (0.40 * trend + 0.45 * momentum + 0.15 * ruhe).where(close.notna())
    return dict(score=score, trend=trend, momentum=momentum, ruhe=ruhe,
                sma50=sma50, sma200=sma200, mom12=mom12, mom6=mom6, vola=vola)


def rsi(close: pd.Series, n: int = 14) -> float:
    d = close.dropna().diff().dropna()
    if len(d) < n * 3:
        return float("nan")
    auf = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    ab = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    if ab == 0:
        return 100.0 if auf > 0 else 50.0
    return float(100 - 100 / (1 + auf / ab))


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> float:
    df = pd.concat([high, low, close], axis=1, keys=["h", "l", "c"]).dropna()
    if len(df) < n * 3:
        return float("nan")
    vor = df.c.shift()
    tr = pd.concat([df.h - df.l, (df.h - vor).abs(), (df.l - vor).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1 / n, adjust=False).mean().iloc[-1])


# ---------- Fundamentaldaten ----------

# Spalte: (Gruppe, höher ist besser)
KENNZAHLEN = {
    "kgv": ("Bewertung", False),
    "ev_ebitda": ("Bewertung", False),
    "fcf_rendite": ("Bewertung", True),
    "roe": ("Qualität", True),
    "marge": ("Qualität", True),
    "verschuldung": ("Qualität", False),
    "zahlungsfaehig": ("Qualität", True),
    "umsatzwachstum": ("Wachstum", True),
    "gewinnwachstum": ("Wachstum", True),
}
GRUPPEN = {"Bewertung": 0.35, "Qualität": 0.40, "Wachstum": 0.25}


def _zahl(x) -> float:
    try:
        x = float(x)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def kennzahlen(info: dict) -> dict:
    """Wählt vergleichbare Kennzahlen aus den Yahoo-Rohdaten."""
    bank = info.get("sector") == "Financial Services"
    kgv = _zahl(info.get("forwardPE"))
    if math.isnan(kgv):
        kgv = _zahl(info.get("trailingPE"))
    if kgv <= 0:  # Verlust: als teuerste Bewertung einordnen
        kgv = float("inf")
    ev = _zahl(info.get("enterpriseToEbitda"))
    if ev <= 0:
        ev = float("inf")
    fcf, mcap = _zahl(info.get("freeCashflow")), _zahl(info.get("marketCap"))
    # Nur rechnen, wenn Bilanz- und Handelswährung übereinstimmen
    gleich = info.get("currency") == info.get("financialCurrency")
    nan = float("nan")
    return {
        "kgv": kgv,
        # Cashflow, EBITDA und Verschuldung sind bei Banken/Versicherern nicht aussagekräftig
        "ev_ebitda": nan if bank else ev,
        "fcf_rendite": fcf / mcap if not bank and gleich and mcap > 0 else nan,
        "roe": _zahl(info.get("returnOnEquity")),
        "marge": _zahl(info.get("profitMargins")),
        "verschuldung": nan if bank else _zahl(info.get("debtToEquity")),
        "zahlungsfaehig": nan if bank else _zahl(info.get("currentRatio")),
        "umsatzwachstum": _zahl(info.get("revenueGrowth")),
        "gewinnwachstum": _zahl(info.get("earningsGrowth")),
    }


def fundamental(roh: pd.DataFrame, sektor: pd.Series, zusatz: dict[str, tuple[pd.Series, float]] | None = None) -> pd.DataFrame:
    """Prozentränge je Kennzahl: halb gegen alle, halb gegen den eigenen Sektor (ab 5 Werten).

    'zusatz' sind weitere Gruppen aus den Kursen: Name -> (Punkte 0-100, Anteil an der Punktzahl).
    """
    raenge = pd.DataFrame(index=roh.index, columns=list(KENNZAHLEN), dtype=float)
    for k, (_, hoch) in KENNZAHLEN.items():
        s = roh[k].astype(float)
        alle = s.rank(pct=True, ascending=hoch) * 100
        je_sektor = s.groupby(sektor).rank(pct=True, ascending=hoch) * 100
        genug = s.groupby(sektor).transform("count") >= 5
        raenge[k] = alle.where(~genug, (alle + je_sektor) / 2)

    out = pd.DataFrame(index=roh.index)
    for g in GRUPPEN:
        out[g] = raenge[[k for k, (gr, _) in KENNZAHLEN.items() if gr == g]].mean(axis=1)
    zusatz = {g: z for g, z in (zusatz or {}).items() if z[1] > 0}
    rest = 1 - sum(w for _, w in zusatz.values())
    gew = pd.Series({g: w * rest for g, w in GRUPPEN.items()} | {g: w for g, (_, w) in zusatz.items()})
    for g, (punkte, _) in zusatz.items():
        out[g] = punkte.reindex(roh.index)
    score = out[list(gew.index)].mul(gew).sum(axis=1) / out[list(gew.index)].notna().mul(gew).sum(axis=1)
    # Zu lückenhafte Daten ergeben keine Punktzahl statt einer scheinbar genauen
    out["score"] = score.where(roh[list(KENNZAHLEN)].notna().sum(axis=1) >= 4)
    return out


# ---------- Signal ----------

def signal(a: dict, cfg: dict) -> tuple[str, str, list[str]]:
    """Liefert (Signal, Handlungsempfehlung, Hinweise) nach festen Regeln.

    Über das Signal entscheidet nur die Punktzahl. Kursverlauf und Trend erscheinen
    als Hinweis, weil die technische Auswahl im Backtest schlechter war als der Durchschnitt.
    """
    kurs, sma50, sma200, score = a["kurs"], a["sma50"], a["sma200"], a["score"]
    if math.isnan(sma200) or math.isnan(a["atr"]):
        return KEINE, "Zu wenig Kurshistorie für eine Bewertung.", []

    warn = []
    tage = a["tage_bis_zahlen"]
    zahlen_nah = tage is not None and 0 <= tage <= cfg["tage_vor_quartalszahlen"]
    if kurs < sma200 and sma50 < sma200:
        warn.append(f"Abwärtstrend: Kurs {1 - kurs / sma200:.0%} unter der 200-Tage-Linie")
    if a["rsi"] > cfg["rsi_ueberhitzt"]:
        warn.append(f"RSI {a['rsi']:.0f}: kurzfristig stark gestiegen")
    if kurs > sma50 + cfg["max_abstand_sma50_in_atr"] * a["atr"]:
        warn.append("Kurs weit über der 50-Tage-Linie")
    if zahlen_nah:
        warn.append(f"Quartalszahlen in {tage} Tagen" if tage > 1 else
                    ("Quartalszahlen morgen" if tage == 1 else "Quartalszahlen heute"))
    if a["markt_schwach"]:
        warn.append("Gesamtmarkt unter der 200-Tage-Linie")

    if math.isnan(score):
        return KEINE, "Zu wenig Fundamentaldaten für eine Bewertung.", warn
    if score < cfg["schwelle_meiden"]:
        return MEIDEN, "Kein Neukauf. Wer die Aktie hält, sollte die Position überprüfen.", warn
    if score >= cfg["schwelle_kauf"]:
        if zahlen_nah:
            return WARTEN, "Quartalszahlen abwarten, danach neu bewerten.", warn
        if a["markt_schwach"] and cfg["marktfilter_blockiert"]:
            return WARTEN, "Aktie stark, Gesamtmarkt schwach. Warten, bis der Index die 200-Tage-Linie zurückerobert.", warn
        return KAUF, ("Wer kaufen will: Limit-Order in der Einstiegszone, "
                      + ("Stop sofort mitsetzen." if cfg["stop_empfehlen"] else
                         "Positionsgröße über die Risikomarke begrenzen.")), warn
    return HALTEN, "Kein Neukauf. Bestehende Position halten, solange der Kurs über der Risikomarke bleibt.", warn


def plan(kurs: float, atr_wert: float, cfg: dict) -> dict:
    risiko = min(cfg["stop_in_atr"] * atr_wert, 0.9 * kurs)
    return dict(einstieg_von=kurs - 0.5 * atr_wert, einstieg_bis=kurs,
                stop=kurs - risiko, ziel=kurs + cfg["ziel_chance_risiko"] * risiko)


def tage_bis(ts, heute: date) -> int | None:
    ts = _zahl(ts)
    if math.isnan(ts):
        return None
    t = (pd.Timestamp(ts, unit="s").date() - heute).days
    return t if t >= 0 else None


# ---------- Backtest ----------

def statistik(wert: pd.Series) -> dict:
    r = wert.pct_change().dropna()
    jahre = (wert.index[-1] - wert.index[0]).days / 365.25
    std = r.std()
    return dict(rendite=float((wert.iloc[-1] / wert.iloc[0]) ** (1 / jahre) - 1),
                vola=float(std * math.sqrt(252)),
                sharpe=float(r.mean() / std * math.sqrt(252)) if std > 0 else 0.0,
                max_verlust=float((wert / wert.cummax() - 1).min()))


def simuliere(close: pd.DataFrame, gewichte: dict, kosten: float) -> pd.Series:
    """Hält die Zielgewichte ab dem Schlusskurs NACH dem Signaltag bis zum nächsten Umbau."""
    tage = close.index
    starts = [tage.get_loc(t) + 1 for t in gewichte if tage.get_loc(t) + 1 < len(tage)]
    ziele = list(gewichte.values())
    kapital, alt, teile = 1.0, pd.Series(dtype=float), []
    for i, start in enumerate(starts):
        ende = starts[i + 1] if i + 1 < len(starts) else len(tage) - 1
        g = ziele[i]
        umsatz = g.sub(alt, fill_value=0).abs().sum()
        kapital *= 1 - umsatz * kosten
        faktor = close[g.index].iloc[start:ende + 1] / close[g.index].iloc[start]
        einzel = faktor * g
        wert = einzel.sum(axis=1) + (1 - g.sum())  # Rest liegt als Cash
        verlauf = kapital * wert
        teile.append(verlauf if i == len(starts) - 1 else verlauf.iloc[:-1])
        kapital = float(verlauf.iloc[-1])
        alt = einzel.iloc[-1] / wert.iloc[-1]
    return pd.concat(teile)


def backtest(close: pd.DataFrame, n: int, kosten: float) -> tuple[pd.Series, pd.Series]:
    """Monatlich die n Aktien mit der höchsten Technik-Punktzahl über der 200-Tage-Linie.

    Vergleich: alle Aktien der Watchlist gleichgewichtet. Beide Reihen tragen
    denselben Survivorship-Bias, deshalb ist das der faire Vergleich.
    """
    t = technik(close)
    gueltig = t["score"].notna() & t["mom12"].notna()
    bereit = gueltig.index[gueltig.sum(axis=1) >= max(2 * n, 20)]
    if len(bereit) < 300:
        raise ValueError("Zu wenig Historie oder zu wenige Aktien für den Backtest")
    tage = pd.Series(bereit, index=bereit)
    monatsende = tage.groupby([bereit.year, bereit.month]).last()[:-1]
    strat, alle = {}, {}
    for d in monatsende:
        ok = gueltig.loc[d]
        kandidaten = t["score"].loc[d][ok & (close.loc[d] > t["sma200"].loc[d])]
        strat[d] = pd.Series(1 / n, index=kandidaten.nlargest(n).index)
        namen = ok.index[ok]
        alle[d] = pd.Series(1 / len(namen), index=namen)
    return simuliere(close, strat, kosten), simuliere(close, alle, kosten)
