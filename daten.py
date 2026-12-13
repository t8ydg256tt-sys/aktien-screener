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
KURS_CACHE = ORDNER / "data" / "kurse.pkl"
PRUEF_CACHE = ORDNER / "data" / "pruefung.json"

# Nur diese Felder werden gespeichert
FELDER = ["longName", "shortName", "sector", "currency", "financialCurrency", "forwardPE",
          "trailingPE", "enterpriseToEbitda", "freeCashflow", "marketCap", "returnOnEquity",
          "profitMargins", "debtToEquity", "revenueGrowth", "earningsGrowth",
          "dividendYield", "earningsTimestampStart", "currentRatio"]

PAKET = 100  # Aktien je Abruf


def watchlist() -> list[str]:
    zeilen = (ORDNER / "watchlist.txt").read_text(encoding="utf-8-sig").splitlines()
    return list(dict.fromkeys(z.split("#")[0].strip().upper() for z in zeilen if z.split("#")[0].strip()))


def kurse(ticker: list[str], zeitraum: str = "10y") -> dict[str, pd.DataFrame]:
    """Bereinigte Kurse und Stückzahlen als Tabellen Close/High/Low/Volume (Zeilen: Tage, Spalten: Kürzel)."""
    def laden(namen):
        teile = []
        for i in range(0, len(namen), PAKET):
            d = yf.download(namen[i:i + PAKET], period=zeitraum, auto_adjust=True, progress=False, threads=8)
            if d is not None and not d.empty:
                teile.append(d[["Close", "High", "Low", "Volume"]].astype("float64"))
            if len(namen) > PAKET:
                print(f"  {min(i + PAKET, len(namen))} von {len(namen)}", flush=True)
        return pd.concat(teile, axis=1) if teile else None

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
    k = {f: roh[f].reindex(columns=ticker).sort_index() for f in ("Close", "High", "Low", "Volume")}
    return {f: d if f == "Volume" else d.where(d > 0) for f, d in k.items()}


def ergaenze(alt: dict, neu: dict) -> tuple[dict, list[str]]:
    """Hängt neue Kurse an die gespeicherte Historie an.

    Dividenden und Splits ändern die bereinigten Kurse rückwirkend um einen festen Faktor.
    Er wird am ersten gemeinsamen Tag gemessen und auf die alte Historie angewendet.
    Liefert auch die Aktien, für die das nicht ging und die komplett neu geladen werden müssen.
    """
    a, n = alt["Close"], neu["Close"]
    gemeinsam = a.index.intersection(n.index)
    beide = a.loc[gemeinsam].notna() & n.loc[gemeinsam].notna()
    faktor, offen = {}, []
    for x in a.columns:
        tage = gemeinsam[beide[x]]
        if len(tage):
            faktor[x] = n.at[tage[0], x] / a.at[tage[0], x]
        elif a[x].notna().any() or n[x].notna().any():
            offen.append(x)
    f = pd.Series(faktor, dtype=float).reindex(a.columns).fillna(1.0)
    # Bei einem Split steigt die Stückzahl im selben Maß, wie der Kurs sinkt
    return {k: pd.concat([alt[k][alt[k].index < n.index[0]] * (1 / f if k == "Volume" else f), neu[k]]) for k in alt}, offen


def kurse_lang(ticker: list[str]) -> dict[str, pd.DataFrame]:
    """25 Jahre Historie: einmal pro Woche komplett, sonst nur der letzte Monat neu."""
    schluessel = (time.strftime("%G-%V"), tuple(ticker), "mit Volumen")
    try:
        stand = pd.read_pickle(KURS_CACHE)
        if stand["schluessel"] == schluessel:
            alt = {k: d.astype("float64") for k, d in stand["kurse"].items()}
            k, offen = ergaenze(alt, kurse(ticker, "1mo"))
            if not offen:
                return k
            if len(offen) <= PAKET:
                voll = kurse(offen, "25y")
                return {f: d.drop(columns=offen).join(voll[f]).reindex(columns=ticker) for f, d in k.items()}
    except Exception as e:  # fehlender oder beschädigter Speicher: einfach neu laden
        if not isinstance(e, FileNotFoundError):
            print("  Kursspeicher nicht nutzbar, lade alles neu.")
    k = kurse(ticker, "25y")
    KURS_CACHE.parent.mkdir(exist_ok=True)
    pd.to_pickle({"schluessel": schluessel, "kurse": {f: d.astype("float32") for f, d in k.items()}}, KURS_CACHE)
    return k


def fundamentaldaten(ticker: list[str], max_alter_h: float) -> dict[str, dict]:
    """Aus dem Cache oder frisch; bei Fehlern wird der alte Stand weiterverwendet."""
    try:
        cache = json.loads(CACHE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        cache = {}
    jetzt = time.time()
    offen = [t for t in ticker if jetzt - cache.get(t, {}).get("_zeit", 0) > max_alter_h * 3600
             or not cache[t].keys() >= set(FELDER)]  # neue Felder sofort nachladen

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

    # Yahoo lässt bei vielen Abrufen einzelne Aktien aus: die fehlenden in Ruhe nachladen
    for runde, (faeden, pause) in enumerate(((6, 0), (3, 15), (2, 30))):
        if not offen:
            break
        if runde:
            print(f"  {len(offen)} Aktien ohne Antwort, lade sie nach ...", flush=True)
            time.sleep(pause)
        with ThreadPoolExecutor(faeden) as pool:
            cache |= {t: info for t, info in pool.map(hole, offen) if info}
        offen = [t for t in offen if cache.get(t, {}).get("_zeit") != jetzt]
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    sammle_fundamentaldaten(cache)
    return {t: cache.get(t, {}) for t in ticker}


def sammle_fundamentaldaten(cache: dict, pfad: Path = FUND_VERLAUF) -> None:
    """Hängt neue Stände an, damit die Fundamental-Punktzahl später geprüft werden kann."""
    spalten = ["datum", "ticker"] + [f for f in FELDER if f not in ("longName", "shortName", "currentRatio")]
    neu = pd.DataFrame([{"datum": time.strftime("%Y-%m-%d", time.localtime(i["_zeit"])), "ticker": t}
                        | {f: i.get(f) for f in spalten[2:]} for t, i in cache.items()], columns=spalten)
    if pfad.exists():
        # Höchstens ein Stand je Aktie und Woche, die Zahlen ändern sich nur quartalsweise
        letzte = pd.to_datetime(pd.read_csv(pfad, usecols=["datum", "ticker"]).groupby("ticker").datum.max())
        abstand = pd.to_datetime(neu.datum) - neu.ticker.map(letzte)
        neu = neu[abstand.isna() | (abstand >= pd.Timedelta(days=6))]
    if len(neu):
        neu.to_csv(pfad, mode="a", header=not pfad.exists(), index=False)


class Pruefspeicher:
    """Merkt sich die langsamen Prüfungen für eine Kalenderwoche.

    Geänderte Watchlist, Einstellungen oder Rechenmodule lösen sofort eine neue Prüfung aus.
    """
    def __init__(self, pfad: Path = PRUEF_CACHE, neu: bool = False):
        h = hashlib.sha256(time.strftime("%G-%V").encode())
        for f in ("watchlist.txt", "config.json", "analyse.py", "prognose.py", "saison.py", "regeln.py", "maerkte.py", "wochen.py", "faktoren.py", "elliott.py"):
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
