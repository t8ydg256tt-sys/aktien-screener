"""Edelmetalle, Rohstoffe, Währungen und Kryptowährungen: Trend, Kursspanne und Saison, getrennt von den Aktien."""
import numpy as np
import pandas as pd

import analyse as an
import muster
import prognose

KRYPTO = "Kryptowährungen"
DEPOT_GRUPPEN = ("Edelmetalle", KRYPTO)  # lassen sich ins Depot eintragen

# Kürzel: (Name, Gruppe, Einheit). Weitere Yahoo-Kürzel lassen sich hier ergänzen.
WERTE = {
    "GC=F": ("Gold", "Edelmetalle", "Unze"),
    "SI=F": ("Silber", "Edelmetalle", "Unze"),
    "PL=F": ("Platin", "Edelmetalle", "Unze"),
    "PA=F": ("Palladium", "Edelmetalle", "Unze"),
    "HG=F": ("Kupfer", "Rohstoffe", "Pfund"),
    "BZ=F": ("Rohöl Brent", "Rohstoffe", "Barrel"),
    "CL=F": ("Rohöl WTI", "Rohstoffe", "Barrel"),
    "NG=F": ("Erdgas (USA)", "Rohstoffe", "MMBtu"),
    "ZW=F": ("Weizen", "Rohstoffe", "Scheffel"),
    "ZC=F": ("Mais", "Rohstoffe", "Scheffel"),
    "ZS=F": ("Sojabohnen", "Rohstoffe", "Scheffel"),
    "KC=F": ("Kaffee", "Rohstoffe", "Pfund"),
    "CC=F": ("Kakao", "Rohstoffe", "Tonne"),
    "SB=F": ("Zucker", "Rohstoffe", "Pfund"),
    "EURUSD=X": ("Euro / US-Dollar", "Währungen", "USD"),
    "EURGBP=X": ("Euro / Britisches Pfund", "Währungen", "GBP"),
    "EURCHF=X": ("Euro / Schweizer Franken", "Währungen", "CHF"),
    "EURJPY=X": ("Euro / Japanischer Yen", "Währungen", "JPY"),
    "EURSEK=X": ("Euro / Schwedische Krone", "Währungen", "SEK"),
    "EURNOK=X": ("Euro / Norwegische Krone", "Währungen", "NOK"),
    "EURPLN=X": ("Euro / Polnischer Zloty", "Währungen", "PLN"),
    "EURCAD=X": ("Euro / Kanadischer Dollar", "Währungen", "CAD"),
    "EURAUD=X": ("Euro / Australischer Dollar", "Währungen", "AUD"),
    "GBPUSD=X": ("Britisches Pfund / US-Dollar", "Währungen", "USD"),
    "JPY=X": ("US-Dollar / Japanischer Yen", "Währungen", "JPY"),
    "CHF=X": ("US-Dollar / Schweizer Franken", "Währungen", "CHF"),
    "BTC-USD": ("Bitcoin", KRYPTO, "BTC"),
    "ETH-USD": ("Ethereum", KRYPTO, "ETH"),
    "BNB-USD": ("BNB", KRYPTO, "BNB"),
    "XRP-USD": ("XRP (Ripple)", KRYPTO, "XRP"),
    "SOL-USD": ("Solana", KRYPTO, "SOL"),
    "ADA-USD": ("Cardano", KRYPTO, "ADA"),
    "DOGE-USD": ("Dogecoin", KRYPTO, "DOGE"),
    "TRX-USD": ("TRON", KRYPTO, "TRX"),
    "LTC-USD": ("Litecoin", KRYPTO, "LTC"),
    "LINK-USD": ("Chainlink", KRYPTO, "LINK"),
    "BCH-USD": ("Bitcoin Cash", KRYPTO, "BCH"),
    "AVAX-USD": ("Avalanche", KRYPTO, "AVAX"),
    "DOT-USD": ("Polkadot", KRYPTO, "DOT"),
    "XLM-USD": ("Stellar", KRYPTO, "XLM"),
}
IN_CENT = {"ZW=F", "ZC=F", "ZS=F", "KC=F", "SB=F"}
AUF, AB, UNKLAR = "Aufwärtstrend", "Abwärtstrend", "Uneinheitlich"


def bereinige(k: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Entfernt Wochenendwerte (auch bei Krypto, damit alle Werte vergleichbar sind) und offensichtliche Fehlkurse der Währungen bei Yahoo.

    Ein Fehlkurs weicht einen Tag lang über 5 % ab, während Vortag und Folgetag nah beieinander
    liegen. Dauerhafte Sprünge wie beim Franken 2015 bleiben erhalten. Vor 2004 sind die
    Währungskurse zu lückenhaft.
    """
    k = {f: d[d.index.dayofweek < 5] for f, d in k.items()}
    waehrung = [x for x in k["Close"] if WERTE[x][1] == "Währungen"]
    c = k["Close"][waehrung]
    vor, nach = c.ffill().shift(), c.bfill().shift(-1)
    falsch = ((c / vor - 1).abs() > 0.05) & ((c / nach - 1).abs() > 0.05) & ((nach / vor - 1).abs() < 0.04)
    weg = (falsch | np.asarray(c.index < "2004-01-01")[:, None]).reindex(columns=k["Close"].columns, fill_value=False)
    return {f: d.mask(weg) for f, d in k.items()}


def richtung(close: pd.DataFrame) -> pd.DataFrame:
    """1 = Kurs und 50-Tage-Linie über der 200-Tage-Linie, -1 = beide darunter, sonst 0."""
    s50, s200 = close.rolling(50).mean(), close.rolling(200).mean()
    auf, ab = (close > s200) & (s50 > s200), (close < s200) & (s50 < s200)
    return auf.astype(int) - ab.astype(int)


def pruefe_trend(close: pd.DataFrame, h: int = 21) -> dict:
    """Setzte sich der Trend im Folgemonat fort? Überschneidungsfreie Stichproben."""
    r = richtung(close).iloc[:-h:h].to_numpy()
    danach = (close.shift(-h) / close - 1).iloc[:-h:h].to_numpy()
    ok = ~np.isnan(danach)
    out = {}
    for name, v in (("auf", 1), ("ab", -1)):
        d = danach[ok & (r == v)]
        out[name] = dict(n=len(d), weiter=float((d * v > 0).mean()) if len(d) else None,
                         mittel=float(d.mean()) if len(d) else None)
    alle = danach[ok]
    out["alle_steigen"] = float((alle > 0).mean()) if len(alle) else None
    return out


def werte_aus(k: dict[str, pd.DataFrame], markt: pd.Series, cfg: dict, speicher=lambda name, rechne: rechne()) -> dict:
    """k: Close/High/Low nur dieser Werte, auf ihrem eigenen Handelskalender."""
    k = bereinige(k)
    close = k["Close"].ffill(limit=5)
    r = richtung(close).iloc[-1]
    vola = close.pct_change(fill_method=None).rolling(126).std().iloc[-1] * np.sqrt(252)
    gruppen, werte = {}, []
    for g in dict.fromkeys(v[1] for v in WERTE.values()):
        namen = [x for x, v in WERTE.items() if v[1] == g and x in close and close[x].notna().iloc[-1]]
        if not namen:
            continue
        # Jede Gruppe wird für sich geprüft, weil Währungen viel ruhiger laufen als Rohstoffe
        p = prognose.prognose(close[namen], markt, lambda n, f, g=g: speicher(f"{g} {n}", f))
        gruppen[g] = dict(pruefung=p["pruefung"], trend=speicher(f"{g} Trend", lambda: pruefe_trend(close[namen])))
        for x in namen:
            c, eigen = close[x], k["Close"][x].dropna()
            if len(eigen) < 260:
                continue
            kurs, a = float(c.iloc[-1]), an.atr(k["High"][x], k["Low"][x], k["Close"][x])
            werte.append(dict(
                ticker=x, name=WERTE[x][0], sektor=g, region="Weltweit", gruppe=g, einheit=WERTE[x][2],
                waehrung="" if g == "Währungen" else "USX" if x in IN_CENT else "USD",
                kurs=kurs, signal={1: AUF, -1: AB, 0: UNKLAR}[int(r[x])], rsi=an.rsi(k["Close"][x]), vola=float(vola[x]),
                tag=float(eigen.pct_change().iloc[-1]), mom6=float(kurs / c.iloc[-127] - 1), mom12=float(kurs / c.iloc[-253] - 1),
                hoch=float(c.iloc[-252:].max()), tief=float(c.iloc[-252:].min()), tage_bis_zahlen=None,
                plan=an.plan(kurs, a, cfg), prognose=p["aktien"][x], muster=muster.werte_aus(eigen),
                chart=[float(f"{v:.5g}") for v in c.iloc[-451:]]))
    return dict(werte=werte, gruppen=gruppen, stand=close.index[-1].strftime("%d.%m.%Y"),
                tage=[d.strftime("%d.%m.%Y") for d in close.index[-252:]])
