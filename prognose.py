"""Wahrscheinlichkeit für steigende Kurse und Kursspannen, geprüft an unbekannten Jahren.

Richtung: logistische Regression auf Trend, Momentum, Schwankung, Marktlage und Saison.
Spanne:   historische Verteilung der Renditen, gemessen in Einheiten der aktuellen Schwankung.
Das Richtungsmodell wird nur benutzt, wenn es in der Prüfung besser war als die
schlichte historische Häufigkeit. Sonst gilt für alle Aktien diese Häufigkeit.
"""
import math

import numpy as np
import pandas as pd

import analyse as an

HORIZONTE = {"1 Woche": 5, "1 Monat": 21, "3 Monate": 63}
QUANTILE = (0.10, 0.50, 0.90)  # 80-%-Spanne und Mitte
SCHRITT = 5                    # nur jeder 5. Handelstag, Nachbartage sind fast identisch
MIN_TAGE = 1800                # rund 7 Jahre Lernphase, damit Saisonmuster erkennbar sind
SAISON_JAHRE = 20              # so viele Vorjahre fließen höchstens ein
SAISON_MIN = 5                 # darunter gilt das Saisonmuster als unbekannt
MIN_T = 1.7                    # Vorsprung je Jahr muss so viele Standardfehler über null liegen


def merkmale(close: pd.DataFrame, markt: pd.Series) -> dict[str, pd.DataFrame]:
    t = an.technik(close)
    m = markt.reindex(close.index).ffill()
    marktlage = (m / m.rolling(200).mean() - 1).clip(-0.2, 0.2) * 10
    breit = lambda s: pd.DataFrame(np.repeat(s.to_numpy()[:, None], close.shape[1], 1), close.index, close.columns)
    return {
        "trend": t["trend"] / 50 - 1,
        "momentum": t["momentum"] / 50 - 1,
        "ruhe": t["ruhe"] / 50 - 1,
        "monat": (close / close.shift(21) - 1).rank(axis=1, pct=True) * 2 - 1,
        "marktlage": breit(marktlage),
    }


def schwankung(close: pd.DataFrame) -> pd.DataFrame:
    """Tages-Schwankung: Mischung aus kurz- und langfristig, weil sie zum Mittel zurückkehrt."""
    r = np.log(close).diff()
    return (0.5 * r.rolling(42).var() + 0.5 * r.rolling(252).var()) ** 0.5


def saison(close: pd.DataFrame, h: int) -> tuple[dict, pd.Series, pd.Series, pd.Series]:
    """Wie lief dasselbe Kalenderfenster (nächste h Handelstage) in den Vorjahren?

    Alle genutzten Fenster waren am jeweiligen Stichtag schon abgeschlossen.
    Liefert die Merkmale und für den letzten Tag: Zahl der Jahre, Jahre im Plus, mittlere Rendite.
    """
    idx, n = close.index, len(close)
    voraus = np.log(close.shift(-h) / close)
    markt = voraus.mean(axis=1)
    rel, mkt = voraus.sub(markt, axis=0).to_numpy(), markt.to_numpy()
    roh = voraus.to_numpy()
    summe, zahl = np.zeros(close.shape), np.zeros(close.shape)
    m_summe, m_zahl = np.zeros(n), np.zeros(n)
    heute = []
    for k in range(1, SAISON_JAHRE + 1):
        ziel = idx - pd.DateOffset(years=k)
        pos = idx.searchsorted(ziel)
        da = (ziel >= idx[0]) & (pos + h < np.arange(n))
        if not da.any():
            break
        werte = np.where(da[:, None], rel[pos], np.nan)
        summe += np.nan_to_num(werte)
        zahl += ~np.isnan(werte)
        mw = np.where(da, mkt[pos], np.nan)
        m_summe += np.nan_to_num(mw)
        m_zahl += ~np.isnan(mw)
        if da[-1]:
            heute.append(roh[pos[-1]])
    # Zum Mittel hin gestaucht (+5), damit wenige Jahre kein starkes Muster vortäuschen
    muster = pd.DataFrame(np.where(zahl >= SAISON_MIN, summe / (zahl + 5), np.nan), idx, close.columns)
    rang = (muster.rank(axis=1, pct=True) * 2 - 1).fillna(0.0)
    # Marktweites Muster im Vergleich zum Durchschnitt aller bis dahin abgeschlossenen Fenster
    ueblich = markt.shift(h).expanding(252).mean().to_numpy()
    m = np.where(m_zahl >= SAISON_MIN, (m_summe - m_zahl * ueblich) / (m_zahl + 5), 0.0)
    m = np.clip(np.nan_to_num(m) / (0.01 * math.sqrt(h)), -1, 1)
    merk = {"saison_aktie": rang,
            "saison_markt": pd.DataFrame(np.repeat(m[:, None], close.shape[1], 1), idx, close.columns)}
    a = pd.DataFrame(heute, columns=close.columns, dtype=float)
    return merk, a.notna().sum(), (a > 0).sum(), np.exp(a.mean()) - 1


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def lerne(X: np.ndarray, y: np.ndarray, straf: float = 0.01) -> np.ndarray:
    """Logistische Regression mit Ridge-Strafe (Newton-Verfahren), Achsenabschnitt zuerst."""
    X = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X.shape[1])
    S = np.eye(X.shape[1]) * straf
    S[0, 0] = 0
    for _ in range(25):
        p = _sigmoid(X @ w)
        H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + S
        d = np.linalg.solve(H, X.T @ (p - y) / len(y) + S @ w)
        w -= d
        if np.abs(d).max() < 1e-8:
            break
    return w


def wahrscheinlichkeit(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return _sigmoid(w[0] + X @ w[1:])


def spannen(z: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Quantile der Verteilung z, so verschoben, dass P(z > 0) genau p ist."""
    return np.quantile(z, QUANTILE)[None, :] - np.quantile(z, 1 - p)[:, None]


GRUPPEN = 4  # getrennte Spannen für ruhige bis unruhige Aktien


def spannen_je_gruppe(sig_lern, z_lern, sig, p) -> np.ndarray:
    """Wie spannen(), aber aus Fällen mit ähnlicher Schwankung.

    Ruhige Aktien weichen gemessen an ihrer Schwankung öfter stark ab als unruhige.
    """
    grenzen = np.quantile(sig_lern, np.linspace(0, 1, GRUPPEN + 1)[1:-1])
    g_lern, g = np.searchsorted(grenzen, sig_lern), np.searchsorted(grenzen, sig)
    q = np.empty((len(sig), len(QUANTILE)))
    for i in range(GRUPPEN):
        if (g == i).any():
            q[g == i] = spannen(z_lern[g_lern == i], p[g == i])
    return q


def beispiele(close: pd.DataFrame, X: dict, sig: pd.DataFrame, h: int) -> pd.DataFrame:
    """Eine Zeile je Aktie und Stichtag; 'pos' ist die Zeilennummer des Stichtags."""
    n = len(close)
    ret = np.log(close.shift(-h) / close)
    teile = {k: v.to_numpy()[:n - h:SCHRITT].ravel() for k, v in X.items()}
    df = pd.DataFrame(teile)
    df["sig"] = sig.to_numpy()[:n - h:SCHRITT].ravel() * math.sqrt(h)
    df["ret"] = ret.to_numpy()[:n - h:SCHRITT].ravel()
    df["pos"] = np.repeat(np.arange(0, n - h, SCHRITT), close.shape[1])
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[df.sig > 0]
    df["z"], df["auf"] = df.ret / df.sig, (df.ret > 0).astype(float)
    return df


def pruefe(df: pd.DataFrame, index: pd.DatetimeIndex, spalten: list[str], h: int) -> pd.DataFrame:
    """Jahr für Jahr: nur mit Ausgängen lernen, die vor Jahresbeginn schon bekannt waren."""
    jahr = index.year.to_numpy()
    teile = []
    for j in np.unique(jahr):
        start = int(np.argmax(jahr == j))
        lern = df[df.pos + h < start]
        test = df[jahr[df.pos.to_numpy()] == j]
        if lern.empty or test.empty or lern.pos.max() - lern.pos.min() < MIN_TAGE:
            continue
        test = test.assign(jahr=j, basis=lern.auf.mean(),
                           p=wahrscheinlichkeit(lerne(lern[spalten].to_numpy(), lern.auf.to_numpy()),
                                                test[spalten].to_numpy()))
        for name, p in (("modell", test.p), ("basis", test.basis)):
            q = spannen_je_gruppe(lern.sig.to_numpy(), lern.z.to_numpy(), test.sig.to_numpy(), p.to_numpy())
            test[f"drin_{name}"] = (test.z.to_numpy() >= q[:, 0]) & (test.z.to_numpy() <= q[:, 2])
        teile.append(test)
    return pd.concat(teile) if teile else pd.DataFrame()


def bewerte(t: pd.DataFrame) -> dict:
    """Vergleicht das Modell mit der schlichten Häufigkeit (Brier-Score, kleiner ist besser)."""
    fehler = pd.DataFrame({"jahr": t.jahr, "m": (t.p - t.auf) ** 2, "b": (t.basis - t.auf) ** 2})
    je_jahr = fehler.groupby("jahr")[["m", "b"]].mean()
    vorteil = float(1 - fehler.m.mean() / fehler.b.mean())
    jahre_besser = int((je_jahr.m < je_jahr.b).sum())
    d = je_jahr.b - je_jahr.m
    # Jahre statt Einzelfälle zählen: Aktien bewegen sich gemeinsam, Einzelfälle sind nicht unabhängig
    t_wert = float(d.mean() / (d.std() / math.sqrt(len(d)))) if len(d) > 2 and d.std() > 0 else 0.0
    nutzbar = vorteil > 0 and jahre_besser >= 0.6 * len(je_jahr) and t_wert >= MIN_T
    stufen = []
    for lo, hi in ((0, .5), (.5, .55), (.55, .6), (.6, .65), (.65, .7), (.7, 1.01)):
        s = t[(t.p >= lo) & (t.p < hi)]
        if len(s) >= 200:
            stufen.append(dict(von=lo, bis=min(hi, 1.0), gesagt=float(s.p.mean()), eingetreten=float(s.auf.mean()), n=len(s)))
    return dict(vorteil=vorteil, t_wert=t_wert, jahre=len(je_jahr), jahre_besser=jahre_besser, nutzbar=bool(nutzbar),
                eingetreten=float(t.auf.mean()), von=int(t.jahr.min()), bis=int(t.jahr.max()),
                spanne_trifft=float(t["drin_modell" if nutzbar else "drin_basis"].mean()),
                # Ruhigstes Viertel der Fälle: dort sind die Spannen erfahrungsgemäß zu eng
                spanne_ruhig=float(t.loc[t.sig <= t.sig.quantile(.25), "drin_modell" if nutzbar else "drin_basis"].mean()),
                faelle=len(t), stufen=stufen)


def prognose(close: pd.DataFrame, markt: pd.Series, speicher=lambda name, rechne: rechne()) -> dict:
    """{'pruefung': {Horizont: ...}, 'aktien': {Kürzel: {Horizont: p, tief, mitte, hoch, saison}}}"""
    grund, sig = merkmale(close, markt), schwankung(close)
    kurs, s = close.iloc[-1], sig.iloc[-1]
    pruefung, aktien = {}, {t: {} for t in close.columns}
    for name, h in HORIZONTE.items():
        sais, jahre, plus, mittel = saison(close, h)
        X = grund | sais
        df = beispiele(close, X, sig, h)
        # Beide Varianten auf denselben Fällen und Jahren, damit der Vergleich fair ist
        varianten = {"ohne": list(grund), "mit": list(X)}

        def benote():
            tests = {v: pruefe(df, close.index, sp, h) for v, sp in varianten.items()} if len(df) else {}
            return {v: bewerte(t) for v, t in tests.items() if not t.empty}

        noten = speicher(f"prognose {name}", benote)
        if not noten:
            continue
        wahl = "mit" if noten["mit"]["vorteil"] > noten["ohne"]["vorteil"] else "ohne"
        g = pruefung[name] = noten[wahl] | dict(
            basis=float(df.auf.mean()), variante=wahl,
            **{f"vorteil_{v}": n["vorteil"] for v, n in noten.items()})
        spalten = varianten[wahl]
        jetzt = pd.DataFrame({k: X[k].iloc[-1] for k in spalten})
        ok = jetzt.notna().all(axis=1) & s.notna() & kurs.notna() & (s > 0)
        namen = list(ok.index[ok])
        if g["nutzbar"]:
            w = lerne(df[spalten].to_numpy(), df.auf.to_numpy())
            p = wahrscheinlichkeit(w, jetzt.loc[namen].to_numpy(dtype=float))
        else:
            p = np.full(len(namen), g["basis"])
        q = spannen_je_gruppe(df.sig.to_numpy(), df.z.to_numpy(), s[namen].to_numpy() * math.sqrt(h), p)
        for i, x in enumerate(namen):
            tief, mitte, hoch = (float(kurs[x] * math.exp(v * s[x] * math.sqrt(h))) for v in q[i])
            aktien[x][name] = dict(p=float(p[i]), tief=tief, mitte=mitte, hoch=hoch,
                                   saison=dict(jahre=int(jahre[x]), plus=int(plus[x]), mittel=float(mittel[x])))
    return dict(pruefung=pruefung, aktien=aktien)
