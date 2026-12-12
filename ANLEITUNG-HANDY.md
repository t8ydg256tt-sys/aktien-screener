# Aktien-Screener als Handy-App

Einmal einrichten, danach läuft alles ohne deinen PC. Kosten: keine.

**Öffentlich sichtbar** sind Programm, Watchlist und Signale. **Nicht hochgeladen** wird dein Depot, es bleibt nur auf deinem Handy.

## 1. Konto und Projekt auf GitHub anlegen

1. Auf <https://github.com> anmelden oder ein kostenloses Konto anlegen.
2. <https://github.com/new> öffnen, als Namen `aktien-screener` eintragen, **Public** wählen.
3. Alle Häkchen (README, .gitignore, Lizenz) weglassen und auf **Create repository** klicken.

## 2. Webseite einschalten

Im neuen Projekt: **Settings → Pages → Source: GitHub Actions** auswählen.

## 3. Hochladen

In PowerShell im Projektordner ausführen, `DEINNAME` durch deinen GitHub-Namen ersetzen:

```powershell
git remote add origin https://github.com/DEINNAME/aktien-screener.git
```

```powershell
git push -u origin main
```

Dabei öffnet sich ein Browserfenster, in dem du dich bei GitHub anmeldest.

## 4. Ersten Lauf abwarten

Im Projekt unter **Actions** startet „App aktualisieren“ von selbst. Nach einigen Minuten erscheint ein grüner Haken. Deine App liegt dann unter:

`https://DEINNAME.github.io/aktien-screener/`

## 5. Auf dem Handy installieren

- **iPhone:** Adresse in Safari öffnen → Teilen-Symbol → **Zum Home-Bildschirm**
- **Android:** Adresse in Chrome öffnen → Menü (⋮) → **App installieren** oder **Zum Startbildschirm hinzufügen**

Trage dein Depot erst **nach** der Installation in der App ein. Vom PC übernimmst du es so: am PC „Sicherung speichern“, Datei aufs Handy schicken, in der App „Sicherung laden“.

## Gut zu wissen

- Neue Kurse kommen werktags gegen 23 Uhr, manchmal später, wenn GitHub ausgelastet ist.
- Sofort aktualisieren: auf GitHub **Actions → App aktualisieren → Run workflow**.
- Ohne Internet zeigt die App den letzten Stand.
- Schlägt ein Lauf fehl, behält die App den letzten guten Stand und GitHub informiert dich in der Regel per E-Mail.
- Andere Aktien: `watchlist.txt` direkt auf GitHub bearbeiten. Die App rechnet danach neu.
