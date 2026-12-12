"""Lädt Kurse und Fundamentaldaten von Yahoo Finance (kostenlos, ohne API-Key)."""
import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yfinance as yf

ORDNER = Path(__file__).parent
logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # fehlende Kürzel meldet screener.py selbst
CACHE = ORDNER / "data" / "fundamental.json"
FUND_VERLAUF = ORDNER / "data" / "fundamental_verlauf.csv"
PRUEF_CACHE = ORDNER / "data" / "pruefung.json"

# Nur diese Felder werden gespeichert
FELDER = ["longName", "shortName", "sector", "currency", "financialCurrency", "forwardPE",
          "trailingPE", "enterpriseToEbitda", "freeCashflow", "marketCap", "returnOnEquity",
          "profitMargins", "debtToEquity", "revenueGrowth", "earningsGrowth",
          "dividendYield", "earningsTimestampStart"]


def watchlist() -> list[str]:
    zeilen = (ORDNER / "watchlist.txt").read_text(encoding="utf-8-sig").splitlines()
    return list(dict.fromkeys(z.split("#")[0].strip().upper() for z in zeilen if z.split("#")[0].strip()))


def kurse(ticker: list[str], zeitraum: str = "10y") -> dict[str, pd.DataFrame]:
    """Bereinigte Kurse als Tabellen Close/High/Low (Zeilen: Tage, Spalten: Kürzel)."""
    def laden(namen):
        return yf.download(namen, period=zeitraum, auto_adjust=True, progress=False, threads=8)

    roh = laden(ticker)
    if roh is None or roh.empty:
        raise RuntimeError("Yahoo Finance liefert keine Kurse. Internetverbindung prüfen oder später erneut versuchen.")
    leer = [t for t in ticker if t not in roh["Close"] or roh["Close"][t].dropna().empty]
    if leer:  # einzelne Aussetzer einmal wiederholen
        time.sleep(2)
        neu = laden(leer)
        if neu is not None and not neu.empty:
            roh = pd.concat([roh.drop(columns=leer, level=1, errors="ignore"), neu], axis=1)
    # Die Dividendenbereinigung erzeugt bei Yahoo weit zurück vereinzelt Kurse <= 0
    return {f: roh[f].reindex(columns=ticker).sort_index().where(lambda d: d > 0) for f in ("Close", "High", "Low")}


def fundamentaldaten(ticker: list[str], max_alter_h: float) -> dict[str, dict]:
    """Aus dem Cache oder frisch; bei Fehlern wird der alte Stand weiterverwendet."""
    try:
        cache = json.loads(CACHE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        cache = {}
    jetzt = time.time()
    offen = [t for t in ticker if jetzt - cache.get(t, {}).get("_zeit", 0) > max_alter_h * 3600]

    def hole(t):
        for versuch in range(2):
            try:
                info = yf.Ticker(t).info
                if info.get("marketCap"):
                    return t, {k: info.get(k) for k in FELDER} | {"_zeit": jetzt}
            except Exception:  # yfinance wirft je nach Fehler sehr verschiedene Typen
                pass
            time.sleep(1.5 * (versuch + 1))
        return t, None

    with ThreadPoolExecutor(6) as pool:
        for t, info in pool.map(hole, offen):
            if info:
                cache[t] = info
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    sammle_fundamentaldaten(cache)
    return {t: cache.get(t, {}) for t in ticker}


def sammle_fundamentaldaten(cache: dict, pfad: Path = FUND_VERLAUF) -> None:
    """Hängt neue Stände an, damit die Fundamental-Punktzahl später geprüft werden kann."""
    spalten = ["datum", "ticker"] + [f for f in FELDER if f not in ("longName", "shortName")]
    neu = pd.DataFrame([{"datum": time.strftime("%Y-%m-%d", time.localtime(i["_zeit"])), "ticker": t}
                        | {f: i.get(f) for f in spalten[2:]} for t, i in cache.items()], columns=spalten)
    if pfad.exists():
        alt = pd.read_csv(pfad, usecols=["datum", "ticker"], dtype=str)
        bekannt = set(zip(alt.datum, alt.ticker))
        neu = neu[[(d, t) not in bekannt for d, t in zip(neu.datum, neu.ticker)]]
    if len(neu):
        neu.to_csv(pfad, mode="a", header=not pfad.exists(), index=False)


class Pruefspeicher:
    """Merkt sich die langsamen Prüfungen für eine Kalenderwoche.

    Geänderte Watchlist, Einstellungen oder Rechenmodule lösen sofort eine neue Prüfung aus.
    """
    def __init__(self, pfad: Path = PRUEF_CACHE, neu: bool = False):
        h = hashlib.sha256(time.strftime("%G-%V").encode())
        for f in ("watchlist.txt", "config.json", "analyse.py", "prognose.py", "saison.py", "regeln.py"):
            h.update((ORDNER / f).read_bytes())
        self.pfad, self.stand = pfad, dict(schluessel=h.hexdigest(), datum=time.strftime("%d.%m.%Y"), werte={})
        if not neu:
            try:
                alt = json.loads(pfad.read_text(encoding="utf-8"))
                if alt["schluessel"] == self.stand["schluessel"]:
                    self.stand = alt
            except (FileNotFoundError, json.JSONDecodeError, KeyError):
                pass

    def __call__(self, name: str, rechne):
        if name not in self.stand["werte"]:
            ergebnis = rechne()
            if not ergebnis:  # z. B. nach einem Datenausfall: nicht für die ganze Woche merken
                return ergebnis
            self.stand["werte"][name] = ergebnis
            self.pfad.parent.mkdir(exist_ok=True)
            self.pfad.write_text(json.dumps(self.stand, ensure_ascii=False), encoding="utf-8")
        return self.stand["werte"][name]
