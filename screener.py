"""Aktien-Screener: analysiert die Watchlist und schreibt dashboard.html.

Aufruf:  python screener.py [--nicht-oeffnen] [--neu-pruefen]
"""
import argparse
import json
import math
import shutil
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

import pandas as pd

import analyse as an
import bilanz
import daten
import elliott
import faktoren
import maerkte as mk
import prognose
import punktetest
import regeln
import saison
import volumen
import wochen

INDEX_US, INDEX_DE, INDEX_EU = "^GSPC", "^GDAXI", "^STOXX50E"
INDIZES = {INDEX_US: "S&P 500", INDEX_DE: "DAX", INDEX_EU: "Euro Stoxx 50"}
WELT_ETF = "EUNL.DE"  # iShares Core MSCI World in Euro, Maßstab der Trefferbilanz
SP500_TR = "^SP500TR"  # inkl. Dividenden, passend zu den bereinigten Aktienkursen
HANDEL, WELLEN = "Handel & Risiko", "Elliott-Wellen"
REIHENFOLGE = {an.KAUF: 0, an.WARTEN: 1, an.HALTEN: 2, an.MEIDEN: 3, an.KEINE: 4}
SEKTOREN = {
    "Technology": "Technologie", "Financial Services": "Finanzen", "Healthcare": "Gesundheit",
    "Consumer Cyclical": "Zyklischer Konsum", "Consumer Defensive": "Basiskonsum",
    "Industrials": "Industrie", "Basic Materials": "Grundstoffe", "Energy": "Energie",
    "Utilities": "Versorger", "Communication Services": "Kommunikation", "Real Estate": "Immobilien"}


def region(t: str) -> str:
    return "Deutschland" if t.endswith(".DE") else "Europa" if "." in t else "USA"


# Manche Börsen notieren in Hundertsteln: Yahoo-Kürzel -> (Währung, Teiler)
UNTEREINHEIT = {"GBp": ("GBP", 100), "GBX": ("GBP", 100), "ZAc": ("ZAR", 100), "ILA": ("ILS", 100), "USX": ("USD", 100)}


# Falls Yahoo keine Stammdaten liefert: Währung aus der Kürzel-Endung
WAEHRUNG_JE_BOERSE = {"SW": "CHF", "CO": "DKK", "L": "GBp", "ST": "SEK", "OL": "NOK", "WA": "PLN", "TO": "CAD", "T": "JPY",
                      "HK": "HKD", "AX": "AUD"} | dict.fromkeys(["DE", "F", "PA", "AS", "MC", "MI", "BR", "LS", "VI", "HE", "IR"], "EUR")


def waehrung(t: str, info: dict) -> str:
    return info.get("currency") or (WAEHRUNG_JE_BOERSE.get(t.rsplit(".", 1)[1], "") if "." in t else "USD")


def wechselkurse(waehrungen: list[str], index: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.Series]:
    """Einheiten je Euro (eine Spalte je Währung) und der Kurs des Welt-ETF, passend zum Index."""
    paar = {w: UNTEREINHEIT.get(w, (w, 1)) for w in waehrungen}
    namen = sorted({f"EUR{g}=X" for g, _ in paar.values()})
    roh = daten.kurse([WELT_ETF] + namen, "10y")["Close"].ffill().reindex(index, method="ffill")
    fx = pd.DataFrame({w: roh[f"EUR{g}=X"] * teiler for w, (g, teiler) in paar.items()}, index=index)
    return fx.assign(EUR=1.0), roh[WELT_ETF]


def heimatindex(t: str) -> str:
    return {"USA": INDEX_US, "Deutschland": INDEX_DE}.get(region(t), INDEX_EU)


def sauber(x):
    """NaN/Inf -> None, damit gültiges JSON entsteht."""
    if isinstance(x, dict):
        return {k: sauber(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sauber(v) for v in x]
    if isinstance(x, float):
        return float(f"{x:.6g}") if math.isfinite(x) else None
    return x


def gruende(a: dict, f: dict) -> list[str]:
    """Die wichtigsten Argumente dafür (+) und dagegen (-) in Klartext."""
    g = []
    texte = {"Bewertung": ("Günstig bewertet", "Teuer bewertet"),
             "Qualität": ("Hohe Rentabilität und solide Bilanz", "Schwache Rentabilität oder hohe Schulden"),
             "Wachstum": ("Überdurchschnittliches Wachstum", "Schwaches Wachstum")}
    for k, (gut, schlecht) in texte.items():
        if f[k] >= 65:
            g.append(f"+{gut} ({f[k]:.0f}/100)")
        elif f[k] <= 35:
            g.append(f"-{schlecht} ({f[k]:.0f}/100)")
    if HANDEL in f and f[HANDEL] >= 65:
        g.append(f"+Ruhiger Kurs, reger Handel ({f[HANDEL]:.0f}/100)")
    elif HANDEL in f and f[HANDEL] <= 35:
        g.append(f"-Unruhiger Kurs oder schwacher Handel ({f[HANDEL]:.0f}/100)")
    if a["vola"] > 0.40:
        g.append(f"-Hohe Schwankung ({a['vola']:.0%} pro Jahr)")
    return g


def analysiere(cfg: dict, speicher) -> dict:
    ticker = daten.watchlist()
    if not ticker:
        raise RuntimeError("watchlist.txt enthält keine Aktien.")
    print(f"Lade Kurse für {len(ticker)} Aktien (der erste Start jeder Woche dauert einige Minuten) ...")
    alles = daten.kurse_lang(ticker + list(INDIZES) + [SP500_TR] + [x for x in mk.WERTE if x not in ticker])
    stueck = alles.pop("Volume")
    # Getrennte Kalender: Währungen werden auch an Börsenfeiertagen gehandelt
    boerse = alles["Close"][ticker + list(INDIZES) + [SP500_TR]].dropna(how="all")
    lang_roh = {f: d.loc[boerse.index, boerse.columns] for f, d in alles.items()}
    offen = alles["Close"][list(mk.WERTE)].dropna(how="all").index
    markt_roh = {f: d.loc[offen, list(mk.WERTE)] for f, d in alles.items()}
    ab = lang_roh["Close"].index[-1] - pd.DateOffset(years=10)
    k = {f: d[d.index >= ab] for f, d in lang_roh.items()}  # Signale und Backtest: 10 Jahre
    print("Lade Fundamentaldaten ...")
    infos = daten.fundamentaldaten(ticker, cfg["fundamentaldaten_cache_stunden"])

    # Feiertage unterscheiden sich je Börse: kurze Lücken mit dem letzten Kurs füllen
    voll = k["Close"].ffill(limit=5)
    close = voll[ticker]
    t = {n: df.iloc[-1] for n, df in an.technik(close).items()}

    roh = pd.DataFrame({x: an.kennzahlen(infos[x]) for x in ticker}).T
    sektor = pd.Series({x: infos[x].get("sector") or "Unbekannt" for x in ticker})
    alt = {f: d.ffill(limit=5) for f, d in lang_roh.items()}
    lang = alt["Close"]
    print("Lade Wechselkurse ...")
    waehrungen = sorted(({waehrung(x, infos[x]) for x in ticker} | {"USD", "USX", "GBP", "CHF"}) - {"EUR", ""})
    fxv, etf = wechselkurse(waehrungen, close.index)
    fx = {w: float(fxv[w].iloc[-1]) for w in fxv}
    print("Rechne Marktfaktoren und suche Elliott-Wellen ...")
    # London notiert in Pence, Dollar oder Euro: ohne Angabe von Yahoo wäre der Umsatz geraten
    je_euro = pd.Series({x: math.nan if x.endswith(".L") and not infos[x].get("currency") else fx.get(waehrung(x, infos[x]), math.nan)
                         for x in ticker})
    markt_f = faktoren.tabelle(lang[ticker], stueck[ticker].reindex(lang.index), je_euro)
    rang = faktoren.raenge(markt_f)
    wellen = elliott.werte_aus(lang[ticker], speicher)
    fund = an.fundamental(roh, sektor, {
        HANDEL: (rang.mean(axis=1).where(rang.notna().sum(axis=1) >= 2), cfg["gewicht_handel_risiko"]),
        WELLEN: (pd.Series({x: 50.0 + 50 * wellen["aktien"].get(x, {}).get("richtung", 0) for x in ticker}), cfg["gewicht_elliott"])})
    gruppen = [g for g in (*an.GRUPPEN, HANDEL, WELLEN) if g in fund]

    maerkte, schwach = [], {}
    for i, name in INDIZES.items():
        s = k["Close"][i].dropna()
        if len(s) < 200:
            schwach[i] = False
            continue
        abstand = float(s.iloc[-1] / s.iloc[-200:].mean() - 1)
        schwach[i] = abstand < 0
        maerkte.append(dict(name=name, stand=float(s.iloc[-1]), abstand=abstand,
                            monat=float(s.iloc[-1] / s.iloc[-22] - 1)))

    heute, aktien, ohne = datetime.now().date(), [], []
    for x in ticker:
        kurs = float(close[x].iloc[-1])
        if math.isnan(kurs):
            ohne.append(x)
            continue
        reg, info = region(x), infos[x]
        a = dict(
            kurs=kurs, score=float(fund["score"][x]),
            sma50=float(t["sma50"][x]), sma200=float(t["sma200"][x]),
            vola=float(t["vola"][x]),
            rsi=an.rsi(k["Close"][x]), atr=an.atr(k["High"][x], k["Low"][x], k["Close"][x]),
            tage_bis_zahlen=an.tage_bis(info.get("earningsTimestampStart"), heute),
            markt_schwach=schwach[heimatindex(x)])
        sig, aktion, warn = an.signal(a, cfg)
        aktien.append(a | dict(
            ticker=x, name=info.get("longName") or info.get("shortName") or x, region=reg,
            sektor=SEKTOREN.get(sektor[x], sektor[x]), waehrung=waehrung(x, info),
            signal=sig, aktion=aktion, warnungen=warn, gruende=gruende(a, fund.loc[x]),
            teil={g: float(fund[g][x]) for g in gruppen},
            faktoren={g: float(v) for g, v in rang.loc[x].items()}, elliott=wellen["aktien"].get(x),
            kz={n: float(v) for n, v in roh.loc[x].items()},
            zahlen_stand=datetime.strptime(info["_stand"], "%Y-%m-%d").strftime("%d.%m.%Y") if info.get("_stand") else None,
            dividende=an._zahl(info.get("dividendYield")),
            tag=float(k["Close"][x].dropna().pct_change().iloc[-1])  # eigene Handelstage, nicht die anderer Börsen
            , mom6=float(t["mom6"][x]),
            plan=an.plan(kurs, a["atr"], cfg) if math.isfinite(a["atr"]) else None,
            # 199 Tage Vorlauf, damit das Dashboard die 200-Tage-Linie selbst rechnen kann
            chart=[float(f"{v:.5g}") for v in close[x].iloc[-451:]]))
    if not aktien:
        raise RuntimeError("Für keine Aktie gibt es Kurse. Bitte die Kürzel in watchlist.txt prüfen.")
    if fehlt := [n for i, n in INDIZES.items() if n not in {m["name"] for m in maerkte}]:
        print("Hinweis: Keine Kurse für", ", ".join(fehlt), "- der Markthinweis fehlt dort.")
    print("Rechne Prognosen und prüfe sie an vergangenen Jahren ...")
    prog = prognose.prognose(lang[ticker], lang[SP500_TR], speicher)
    print("Suche Saisonmuster und prüfe sie an den Folgejahren ...")
    kal = saison.kalender(*(alt[f][ticker] for f in ("Close", "High", "Low")), speicher)
    print("Untersuche Wochenschwankungen ...")
    woch = wochen.werte_aus(lang[ticker], speicher)
    print("Prüfe Stop und Marktfilter ...")

    def pruefe_regeln():
        schnitt = lang[list(INDIZES)].rolling(200).mean()
        ok = (lang[list(INDIZES)] > schnitt) | schnitt.isna()
        markt_ok = pd.DataFrame({x: ok[heimatindex(x)] for x in ticker})
        return regeln.pruefe(*(alt[f][ticker] for f in ("Close", "High", "Low")), markt_ok, cfg)

    regel = speicher("regeln", pruefe_regeln)
    print("Werte Rohstoffe, Währungen und Krypto aus ...")
    markt = mk.werte_aus(markt_roh, lang[SP500_TR], cfg, speicher)
    for a in aktien:
        a["prognose"] = prog["aktien"][a["ticker"]]
        a["woche"] = woch["aktien"].get(a["ticker"])
    aktien.sort(key=lambda a: (REIHENFOLGE[a["signal"]], -(a["score"] if a["score"] == a["score"] else 0)))

    print("Rechne Backtest ...")
    heutige = {a["ticker"]: a for a in aktien}
    for x, a in heutige.items():
        v = a["volumen"] = volumen.werte_aus(k["Close"][x], stueck[x], je_euro[x])
        a["wenig_handel"] = bool(v and v["umsatz"] < cfg["min_umsatz_mio_euro"] * 1e6)
        if a["wenig_handel"]:
            mio = f"{v['umsatz'] / 1e6:.1f}".replace(".", ",")
            a["warnungen"].append(f"Geringer Handel: nur rund {mio} Mio. € pro Tag")
    in_euro = pd.DataFrame({x: close[x] / fxv[a["waehrung"]] for x, a in heutige.items() if a["waehrung"] in fx},
                           index=close.index)
    depotwerte = [m for m in markt["werte"] if m["gruppe"] in mk.DEPOT_GRUPPEN]
    mit_markt = in_euro.assign(**{m["ticker"]: markt_roh["Close"][m["ticker"]].reindex(close.index, method="ffill") / fxv["USD"]
                                   for m in depotwerte})
    stand = close.index[-1].strftime("%d.%m.%Y")
    verlauf = protokolliere(stand, aktien, bilanz.regelstand(cfg))
    for x, w in bilanz.wechsel(verlauf).items():
        if x in heutige:
            heutige[x] |= dict(signal_seit=w["seit"], signal_vorher=w["vorher"], durch_regeln=w["durch_regeln"])

    # Wochenrenditen, weil die Börsen nicht gleichzeitig geöffnet sind
    woche = mit_markt.iloc[-520:].resample("W").last().pct_change(fill_method=None)
    korr = woche.corr(min_periods=52).round(2)

    return dict(
        erstellt=datetime.now().strftime("%d.%m.%Y %H:%M"), stand=stand,
        tage=[d.strftime("%d.%m.%Y") for d in close.index[-252:]], aktien=aktien, maerkte=maerkte,
        fx=fx, fx_verlauf={w: fxv[w].iloc[-451:].tolist() for w in fxv}, ohne=ohne, pruefung=prog["pruefung"], saison=kal, regeln=regel, markt=markt | dict(depot=mk.DEPOT_GRUPPEN),
        tage_lang=[d.strftime("%d.%m.%Y") for d in close.index[-451:]], wellen=wellen["pruefung"],
        faktoren=speicher("faktoren", lambda: faktoren.pruefe(lang[ticker], markt_f)),
        wochen=dict(tage=woch["tage"], pruefung=woch["pruefung"]),
        regelstand=bilanz.regelstand(cfg), punktetest=teste_punkte(in_euro, markt_f, cfg),
        geprueft=speicher.stand["datum"], bilanz=bilanz.werte_aus(verlauf, in_euro, etf),
        # untere Dreiecksmatrix in Prozent, hält die Datei klein
        korr=dict(namen=list(korr), werte=[[None if v != v else round(v * 100) for v in z[:i]]
                                           for i, z in enumerate(korr.to_numpy().tolist())]),
        backtest=rechne_backtest(close, voll[SP500_TR], cfg), cfg=cfg)


def rechne_backtest(close: pd.DataFrame, sp: pd.Series, cfg: dict) -> dict | None:
    try:
        strat, alle = an.backtest(close, cfg["backtest_positionen"], cfg["backtest_kosten_pro_umsatz"])
    except ValueError as e:
        print(f"Backtest übersprungen: {e}")
        return None
    reihen = {f"Top {cfg['backtest_positionen']} nach Technik": strat, "Gesamte Watchlist": alle}
    sp = sp.reindex(strat.index).ffill()
    if sp.notna().all():
        reihen["S&P 500"] = sp / sp.iloc[0]
    woche = {n: s.resample("W").last().dropna() for n, s in reihen.items()}
    erste = next(iter(woche.values()))
    return dict(tage=[d.strftime("%d.%m.%Y") for d in erste.index],
                reihen=[dict(name=n, werte=(s * 100).tolist(), **an.statistik(reihen[n]))
                        for n, s in woche.items()])


def teste_punkte(kurse_eur: pd.DataFrame, markt_f: dict, cfg: dict) -> dict:
    if not daten.FUND_VERLAUF.exists():
        return dict(seit=None, zeitraeume={})
    return punktetest.pruefe(pd.read_csv(daten.FUND_VERLAUF), kurse_eur, markt_f, HANDEL, cfg["gewicht_handel_risiko"])


def protokolliere(stand: str, aktien: list[dict], regeln: str) -> pd.DataFrame:
    """Hält die Signale jedes Handelstags fest, um sie später an der Realität zu messen."""
    pfad = daten.ORDNER / "data" / "signal_verlauf.csv"
    neu = pd.DataFrame([dict(datum=stand, ticker=a["ticker"], signal=a["signal"],
                             punkte=round(a["score"], 1), kurs=round(a["kurs"], 4), regeln=regeln) for a in aktien])
    if pfad.exists():
        alt = pd.read_csv(pfad, dtype={"datum": str})
        neu = pd.concat([alt[alt.datum != stand], neu])
    neu.to_csv(pfad, index=False)
    return bilanz.lies(pfad)


APP_KOPF = """<link rel="manifest" href="manifest.webmanifest">
<link rel="icon" href="icon-192.png"><link rel="apple-touch-icon" href="icon-180.png">
<meta name="theme-color" content="#f9f9f9" media="(prefers-color-scheme:light)"><meta name="theme-color" content="#0b0b0b" media="(prefers-color-scheme:dark)">
<meta name="robots" content="noindex">
<script>document.documentElement.classList.add("app"); if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js")</script>"""


def schreibe_app(html: str, ordner: Path, erg: dict) -> None:
    """Webseite, die sich am Handy als App installieren lässt."""
    if len(erg["ohne"]) > 0.3 * (len(erg["ohne"]) + len(erg["aktien"])):
        raise RuntimeError("Zu viele Aktien ohne Kurse. Die App behält den letzten guten Stand.")
    if sum(a["signal"] == an.KEINE for a in erg["aktien"]) > 0.3 * len(erg["aktien"]):
        raise RuntimeError("Zu viele Aktien ohne Fundamentaldaten. Die App behält den letzten guten Stand.")
    shutil.copytree(daten.ORDNER / "app_vorlage", ordner, dirs_exist_ok=True)
    (ordner / "index.html").write_text(html.replace("<!--APP-->", APP_KOPF), encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Aktien-Screener")
    p.add_argument("--nicht-oeffnen", action="store_true", help="Dashboard nicht im Browser öffnen")
    p.add_argument("--neu-pruefen", action="store_true", help="Alle Prüfungen sofort neu rechnen statt einmal pro Woche")
    p.add_argument("--app", type=Path, metavar="ORDNER", help="Zusätzlich die Handy-App in diesen Ordner schreiben")
    args = p.parse_args()
    cfg = json.loads((daten.ORDNER / "config.json").read_text(encoding="utf-8-sig"))

    erg = analysiere(cfg, daten.Pruefspeicher(neu=args.neu_pruefen))
    vorlage = (daten.ORDNER / "vorlage.html").read_text(encoding="utf-8")
    js = json.dumps(sauber(erg), ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    ziel = daten.ORDNER / "dashboard.html"
    html = vorlage.replace("/*DATEN*/null", js)
    ziel.write_text(html, encoding="utf-8")
    if args.app:
        schreibe_app(html, args.app, erg)

    print(f"\nKurse bis {erg['stand']}")
    for s, n in pd.Series([a["signal"] for a in erg["aktien"]]).value_counts().items():
        print(f"  {s:18} {n}")
    for a in [a for a in erg["aktien"] if a["signal"] == an.KAUF][:10]:
        print(f"  {a['ticker']:9} {a['score']:3.0f} Punkte  {a['name']}")
    if erg["ohne"]:
        print("Ohne Kursdaten (Kürzel prüfen):", ", ".join(erg["ohne"]))
    if erg["backtest"]:
        for r in erg["backtest"]["reihen"]:
            print(f"  {r['name']:22} {r['rendite']:6.1%} p. a.  Sharpe {r['sharpe']:.2f}  max. Verlust {r['max_verlust']:.0%}")
    for name, g in erg["pruefung"].items():
        print(f"  Prognose {name}: Vorteil gegenüber Durchschnitt ohne Saison {g['vorteil_ohne']:+.2%}, mit Saison {g['vorteil_mit']:+.2%}")
        print(f"  Prognose {name}: Richtung {'nutzbar' if g['nutzbar'] else 'nicht vorhersagbar'}, "
              f"80-%-Kursspanne traf in {g['spanne_trifft']:.0%} der Fälle")
    for name, g in erg["saison"]["pruefung"].items():
        print(f"  Saisonmuster '{name}': historisch {g['versprochen']:.0%}, danach eingetreten {g['eingetreten']:.0%} "
              f"(alle Aktien im selben Zeitraum {g['alle']:.0%})")
    for name in ("gefallen", "gestiegen"):
        if w := erg["wochen"]["pruefung"].get(name):
            print(f"  Nach stark {name}en Wochen: {w['vorteil']:+.2%} gegenüber allen Aktien, t {w['t_wert']:.1f}, "
                  f"{w['jahre_gleich']} von {w['jahre']} Jahren, {'nutzbar' if w['nutzbar'] else 'nicht nutzbar'}")
    for name, v in erg["faktoren"].items():
        print(f"  Faktor {name:10} {v['vorteil']:+.2%} je Monat gegenüber allen Aktien, t {v['t_wert']:.1f}, {'nutzbar' if v['nutzbar'] else 'kein Vorteil'}")
    if v := erg["wellen"].get("gesamt"):
        print(f"  Elliott-Wellen: steigende minus fallende Muster {v['vorteil']:+.2%} in 3 Monaten, t {v['t_wert']:.1f}, {'nutzbar' if v['nutzbar'] else 'kein Vorteil'}")
    for g, v in erg["markt"]["gruppen"].items():
        t = v["trend"]
        print(f"  {g}: Aufwärtstrend ging in {t['auf']['weiter'] or 0:.0%}, Abwärtstrend in {t['ab']['weiter'] or 0:.0%} der Monate weiter "
              f"(gestiegen in allen Monaten: {t['alle_steigen'] or 0:.0%})")
    for name, v in (erg["regeln"] or {"varianten": {}})["varianten"].items():
        print(f"  Regeltest {name:7} {v['rendite']:6.1%} p. a.  Sharpe {v['sharpe']:.2f}  max. Verlust {v['max_verlust']:.0%}")
    print(f"\nDashboard: {ziel}")
    if not args.nicht_oeffnen:
        webbrowser.open(ziel.as_uri())


if __name__ == "__main__":
    try:
        main()
    except PermissionError as e:
        sys.exit(f"\nDatei ist gesperrt: {e.filename}\nBitte in Excel oder anderen Programmen schließen und neu starten.")
    except json.JSONDecodeError as e:
        sys.exit(f"\nconfig.json ist fehlerhaft (Zeile {e.lineno}): {e.msg}")
    except RuntimeError as e:
        sys.exit(f"\n{e}")
