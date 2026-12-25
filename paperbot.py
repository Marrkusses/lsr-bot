"""
LSR Paper-Bot v2.9  –  Papertrading mit Bestätigung (kein echtes Geld, keine Börsen-Keys)

Was er macht:
  * Holt alle 5 Minuten die neuesten 5m-Kerzen von Binance (öffentliche Marktdaten).
  * LIVE (BTCUSDT): prüft mit derselben Logik wie Indikator v3 / Backtest auf ein Signal
    und fragt dich (Telegram-Knöpfe oder Popup): Trade nehmen? Ja / Nein.
  * SCHATTENMODUS: protokolliert ohne Nachfrage
      - BTC-Signale, denen genau eine Regel gefehlt hat (Bias, Killzone, 3. Bestätigung)
      - Signale auf weiteren Märkten (ETH, SOL, XRP, Gold/PAXG), die im Backtest noch
        nicht gut genug waren
    und verfolgt, wie sie ausgegangen wären. So lernen wir aus viel mehr Daten.
  * Alles landet in journal.csv (Spalten mode = live/schatten, reason = was gefehlt hat).

  * TRENDFOLGE (ab v2.6): zweiter Papier-Test auf vielen Coins (4h-Kerzen, EMA 20/50) mit
    eigenem Papierkonto und eigener Datei trend_journal.csv. Beeinflusst die BTC-Trades nicht.

Handy (iPhone/Android): Signale mit Ja/Nein-Knöpfen über Telegram, siehe LIESMICH.md.

Updates: Telegram-Befehl /update holt die neueste Version aus deinem GitHub-Repo
         (Einstellung in update.json), testet sie und startet neu. /rollback = zurück.

Starten:  python paperbot.py            (Live)
          python paperbot.py --test     (einmal prüfen, ob Daten + Logik laufen)
"""
import csv, heapq, json, os, sys, time, datetime as dt, urllib.request
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from engine import prep, run  # noqa: E402

# ─────────────── Einstellungen (= Indikator v3 Standardwerte) ───────────────
CFG = dict(
    live_symbols=["BTCUSDT"],                    # nur hier wirst du gefragt
    shadow_symbols=["ETHUSDT", "SOLUSDT", "XRPUSDT", "PAXGUSDT"],   # nur protokollieren
    shadow=True,                                 # Schattenmodus an/aus
    levels=[0, 0, 1, 1, 1, 1],   # 1h, 4h, Asia, London, NY, Vortag  (1 = an)
    bias="streng",               # "streng", "auto" oder "beide"
    pivLen=3, legLen=30, sweepWin=30,
    useBOS=1, useIFVG=1, fibMode=1, fibLvl=0.79, minRev=3,
    useFVG=1, useEQ=1, useBB=1, useOB=1, minConf=1, entryWin=40,
    slBufATR=0.6, minRR=3.0, killzones=True, beR=1.5,   # v2.4: Ziel >= 3R, Stop auf Einstand ab +1,5R
    start_balance=10000.0, risk_pct=0.5,       # Papierkonto, Risiko pro Trade in %
    auto_trade=True,             # Testphase: Bot bucht jedes BTC-Signal selbst aufs Papierkonto (ohne Frage)
    notify_trades=False,         # im Auto-Modus keine Einzelnachrichten, nur Tages- und Wochenbericht
    popup_timeout_min=4,                         # ohne Antwort -> "keine Antwort", wird trotzdem bewertet
)
# Schatten-Varianten für Live-Märkte: jeweils genau eine Regel gelockert
SHADOW_VARIANTS = {
    "ohne Bias-Filter": dict(bias="beide"),
    "außerhalb Killzone": dict(killzones=False),
    "nur 2 von 3 Bestätigungen": dict(minRev=2),
}
JOURNAL = os.path.join(HERE, "journal.csv")
STATE = os.path.join(HERE, "state.json")
FIELDS = ["id", "symbol", "mode", "reason", "signal_time_utc", "side", "entry", "sl", "tp", "risk_usd",
          "decision", "status", "exit_time_utc", "exit_price", "r", "pnl_usd", "be_moved", "risk_per_unit",
          "killzone", "levels", "reversal", "confluences", "note", "varianten"]
# Jeder Trade wird zusätzlich mit diesen Ausstiegen durchgerechnet (feste Ziele in R, optional Einstand)
EXIT_VARIANTS = {"2R": (2.0, 0.0), "2R+BE1": (2.0, 1.0), "3R": (3.0, 0.0), "3R+BE1.5": (3.0, 1.5)}
TAKEN = ("angenommen", "auto")     # zählt aufs Papierkonto
AUTO = {"on": True}                # aktueller Modus, umschaltbar mit /auto an|aus (gespeichert in state.json)
LEVEL_NAMES = {0: "1h", 1: "4h", 2: "Asia", 3: "London", 4: "NY", 5: "Vortag"}
API = ["https://data-api.binance.vision/api/v3/klines", "https://api.binance.com/api/v3/klines"]
TG_FILE = os.path.join(HERE, "telegram.json")   # {"token": "..."}  – bleibt nur auf deinem PC
VERSION = "2.9"
UPDATE_FILE = os.path.join(HERE, "update.json")  # {"repo": "github-name/lsr-bot", "branch": "main"}
CODE_FILES = ["engine.py", "paperbot.py", "score_table.json"]
SCORE_FILE = os.path.join(HERE, "score_table.json")
BACKUP_DIR = os.path.join(HERE, "backup")

# ─────────────── Trendfolge: zweiter Papier-Test, unabhängig von der BTC-Strategie ───────────────
# Regeln wie im 40-Coin-Vergleich vom Dezember 2026: EMA 20 kreuzt EMA 50 auf 4h-Kerzen → Einstieg,
# Stop 3 ATR (fest), Ausstieg am Gegenkreuz. Steht hier und nicht in einer eigenen Datei, weil
# ältere Bot-Versionen beim /update nur die Dateien aus CODE_FILES holen.
TREND = dict(
    on=True,
    symbols=["BTCUSDT", "ETHUSDT", "XRPUSDT", "LINKUSDT", "LTCUSDT", "DOGEUSDT", "DOTUSDT",
             "BCHUSDT", "XLMUSDT", "ADAUSDT", "UNIUSDT", "SUSHIUSDT", "YFIUSDT", "BNBUSDT",
             "TRXUSDT", "CRVUSDT", "AAVEUSDT", "GRTUSDT", "1INCHUSDT", "ETCUSDT", "XTZUSDT",
             "SOLUSDT", "VETUSDT", "IOSTUSDT", "AVAXUSDT", "ZECUSDT", "ATOMUSDT", "BANDUSDT",
             "SNXUSDT", "THETAUSDT", "RSRUSDT", "NEOUSDT", "FILUSDT", "COMPUSDT"],
    fast=20, slow=50, atrLen=14, slATR=3.0,
    start_balance=10000.0,
    risk_pct=0.05,        # klein, weil viele Trades gleichzeitig offen sind (größter Rückgang im Test: rund 430R)
    cost=0.001,           # Gebühren hin und zurück; Funding ist nicht enthalten
)

# ─────────────── Schutzregeln (gelten für beide Papierkonten getrennt) ───────────────
# Bei einer Pause werden Signale weiter aufgezeichnet und bewertet, nur nicht aufs Konto gebucht.
# In der Lernphase aus (Markos Wunsch, 2026-12-23): Der Bot rechnet nur mit, was sie gebracht hätten.
# VOR ECHTEM GELD WIEDER EINSCHALTEN. Umschalten mit /schutz an|aus (gespeichert in state.json).
GUARD = dict(
    on=False,
    day_loss_pct=1.0,     # so viel % Verlust an einem Tag (deutsche Zeit) → Pause bis Mitternacht
    dd_pct=10.0,          # so viel % unter dem Höchststand → Risiko pro Trade wird verkleinert ...
    dd_factor=0.5,        # ... auf diesen Anteil, bis das Konto sich erholt hat
)

# ─────────────── Simulation (/simulation) ───────────────
# Wochenergebnisse in R nach Gebühren aus dem Backtest (Dezember 2026). Ganze Wochen statt einzelner
# Trades, weil Trades derselben Woche oft gemeinsam gewinnen oder verlieren.
SIM = dict(paths=10000, weeks=52, min_trades=50, min_weeks=26)
SIM_WEEKS_BTC = [float(x) for x in (      # BTC-Strategie, 2020 bis November 2026
    "-2.1 -1.2 2.8 -1.2 -0.1 1.7 -2.5 1.9 -1.2 -0.2 0.9 -1.1 -2.2 -0.1 0 2.9 -1.2 -1 -2.1 -2.1 -1.1 -3.5 0.7 0.6 "
    "5.7 -1.1 -2.6 -2.6 -1.6 -0.7 -1.2 -0.2 1.6 -3.3 0.5 -2.2 -0.4 -2.3 2.1 1.6 -3.6 -0.4 -1.1 1.8 -1 0 -1 -3.2 "
    "-2.3 2.8 -2.2 -1.1 1.9 -2 2.7 1.9 -2.2 -1 -2.1 -2.1 0 0.8 1.9 -1 -1.1 -1.1 -1 -3.1 1.7 0 -1.1 4.8 "
    "-2.1 -0.1 -2.1 5.9 4.1 -1.1 0 -2.2 -2.4 -1.1 4.6 -2.1 0 -2.3 -3.3 -1.1 2.9 2.9 -1.3 -2.3 -2.2 1.9 -1.1 -1.1 "
    "-2.2 -2.3 -0.1 -3.4 1.9 -4.3 -1 0 -1.1 1.8 -1.2 -1 -1.2 1.9 -1.1 2.9 -2.1 -0.3 -0.4 -0.5 0 -0.4 -0.4 -3.6 "
    "1.9 -4.4 1.9 -1.2 -0.3 -2.2 0.1 0 1.9 -2.1 2.9 3.8 2.8 -2.2 -2.3 -1.1 0 -0.2 -0.1 -2.1 -0.1 -3.3 -1.1 -2.1 "
    "2.9 -4.7 2.6 3.1 1.7 -1.1 0 -1.3 -2.3 0.1 -0.1 0 0 0 -1.1 -2.1 3.1 -1.1 -1.2 -0.1 -0.2 5 0 -3.2 "
    "-2.2 1.5 -1.9 -1.4 0 -1.1 -1.3 -0.1 -2.3 2.1 -1.5 -1.2 -5.8 -3.3 -1.3 0 0.2 -1.3 -0.6 5.8 0 -2.4 -1.1 -2.6 "
    "0 -3 1.6 2.7 -3.8 0 1.8 -3.7 -1.2 -1.2 -1.2 -1.4 2.6 1.7 -3.7 -1.2 1.8 -1 0.7 -2.6 4.1 0.6 0.6 0 "
    "0.6 -3.3 1.8 0 -1.2 0.5 3 5.6 0 -1.1 9.4 -1.3 0.6 -3.4 -4.4 2.9 -0.1 -1.2 2.8 3.4 5.7 0.6 -1.2 -0.1 "
    "-0.1 -2.2 1.6 -3.4 -0.2 1.5 -2.4 0.5 -1.5 1.7 1.2 -0.8 2.9 -1 -1.2 0.5 -0.1 -3.5 -2.2 -1.1 -2.4 2.2 1.7 0 "
    "-1.1 -0.1 -3.3 0 1.7 -2.1 -0.2 -3.3 -1.1 3.5 -1.2 1.7 4.8 0 1.5 -2.6 -1.8 -1.2 -1.6 1.6 1.4 5.6 -6.1 5.2 "
    "-1.1 -1.2 2.6 -1.1 1.3 2.9 5.5 0 0 0 0 2.5 -2.3 4.7 -0.3 1.8 -2.3 5.8 3 0 -2.4 2.7 -0.3 1.5 "
    "-0.1 2.6 4.1 -3 -2.3 4.2 -1.3 -1.2 5.8 1.8 1.6 1.9 0 2.8 -3.5 -1.2 -4.6 -0.2 3.9 -1.1 -2.2 0.5 1.6 0 "
    "-1.2 2.9 -1.2 -1.1 -1.3 -0.2 -0.7 2.7 2.9 5 1.8 -4.6 0.3 -4.7 0 -1.1 -1.1 2.7 0.6 1.7 -1.2 -1.1 4.6 5 ").split()]
SIM_WEEKS_TREND = [float(x) for x in (    # Trendfolge auf den 34 Coins, Februar 2021 bis November 2026
    "1 14.7 14.9 -7.7 -17.7 7.2 -3.5 -3.8 34.6 37 28.9 -50.5 -4.4 30.3 -24.1 49.3 -18.3 -24.9 -3.1 -0.7 32.3 -21 -9.9 23.6 "
    "-9.3 40.2 36.4 116.3 29.5 -24 41.4 -76.4 -15.4 14.7 -5.2 -6 -7.9 1.6 -28.6 4.6 -5.4 7.9 0.6 15.4 -3.3 9.4 14.1 -40.2 "
    "19.3 -12.1 58.3 2.4 -9.1 -9.3 -0.1 2 -28.1 -10.1 1.8 90.2 53.1 -57.6 11.4 -20 28.7 12.3 49.7 10.8 1.6 -32.3 25.8 21 "
    "-24.5 -8 -15.6 -29.6 30.6 -30.4 12 -0.7 21.7 27.4 -25.3 -25.4 -13.4 -12.9 -5.1 -23.9 16.9 -9.9 32 16.5 -34.1 6.2 -16.4 -5.5 "
    "-20.6 28.7 11.1 4.9 27 177.2 53.5 49.7 -69.2 -23 -15.7 -20.8 22.1 9.6 -36.2 -20.6 -10 -13.4 20.8 -40.4 -9.7 5.3 23 -7.3 "
    "-13.3 -31.5 78.4 -7.1 33.6 38.3 -36.3 -10.4 -13.4 -14.1 6.2 -6.9 64.9 6.5 -33.9 -6.3 -18 3.1 24.1 -50.4 5.5 2.3 76.2 99.2 "
    "126.2 -70.7 -32.4 -13 63.2 -61.2 -14.6 -19.7 10.6 -36.1 -2 -3.5 -19.1 15.3 84.3 32.4 170 81.2 -51 -19.5 0.3 -33.5 37 -7.9 "
    "-18.4 -7.2 -17.5 -31.5 37.4 -14.8 -16.4 20.4 34 -19.9 32.7 -14.6 37 -38.9 37.4 -7.7 -8.9 24.3 -26.5 -7.4 -24 -11.1 41.1 -65.3 "
    "-4.7 5.6 -35.2 -1.9 38.8 70.9 250.9 107.3 172.6 -175.9 10 -9.7 -1.6 -43.5 -37.3 1.8 18.7 16.9 -19.6 -25.8 -18.4 35.9 -5 -21.2 "
    "-2.3 36.1 -30.8 -6.4 31.2 -5.8 24.3 -47.2 -20.8 9.8 -9.4 -43.4 34.4 -29.5 -47.4 91.1 122.2 -51.7 -2.2 -1.1 -12.5 -24.2 -20.1 -3.6 "
    "15.5 -27.5 17.2 3.3 29.7 10.3 9.3 -3.5 42.9 -23 25.6 -18.1 -23.4 -16.4 11.8 -6.7 0.9 -6.6 -40.3 20.9 58.6 30.1 -26.8 -4.2 "
    "-48.4 -7.8 -13.5 -8.2 -1 -19.3 -30.8 -16.9 12.5 -25.4 51.8 -39 7 18.4 60.7 -10.4 -23.8 21.4 -7.1 -12.9 -14.1 -14.3 0 -10.2 "
    "9.9 115.5 -47.5 41.6 -37.7 -2.1 54.8 -24.6 -27.9 10.8 -5.8 12.9 13.9 35.4 18.7 -3.8 ").split()]
TREND_JOURNAL = os.path.join(HERE, "trend_journal.csv")
TREND_FIELDS = ["id", "symbol", "signal_time_utc", "side", "entry", "sl", "risk_per_unit", "risk_usd", "status",
                "exit_time_utc", "exit_price", "r_brutto", "kosten_r", "r", "pnl_usd", "letzter_kurs", "konto"]


def fmt(x):
    x = float(x)
    return f"{x:.2f}" if abs(x) >= 100 else f"{x:.4f}" if abs(x) >= 1 else f"{x:.6f}"


# ─────────────── Telegram (Handy) ───────────────
class Telegram:
    def __init__(self):
        self.cfg = json.load(open(TG_FILE, encoding="utf-8")) if os.path.exists(TG_FILE) else {}
        self.token = (os.environ.get("LSR_TG_TOKEN") or self.cfg.get("token", "")).strip()
        self.offset = None

    @property
    def on(self):
        return bool(self.token)

    def _call(self, method, params, timeout=35):
        data = json.dumps(params).encode()
        req = urllib.request.Request(f"https://api.telegram.org/bot{self.token}/{method}", data=data,
                                     headers={"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=timeout))

    def updates(self, wait=0):
        p = {"timeout": wait, "allowed_updates": ["message", "callback_query"]}
        if self.offset is not None:
            p["offset"] = self.offset
        res = self._call("getUpdates", p, timeout=wait + 15).get("result", [])
        if res:
            self.offset = res[-1]["update_id"] + 1
        return res

    def link_chat(self):
        """Wartet, bis du dem Bot in Telegram /start schickst, und merkt sich deinen Chat."""
        if self.cfg.get("chat_id"):
            return
        log("Telegram: Öffne deinen Bot in Telegram und schick ihm /start ...")
        while not self.cfg.get("chat_id"):
            for u in self.updates(wait=30):
                m = u.get("message")
                if m and m.get("text", "").startswith("/start"):
                    self.cfg["chat_id"] = m["chat"]["id"]
                    json.dump(self.cfg, open(TG_FILE, "w", encoding="utf-8"))
                    self.send("✅ LSR Paper-Bot verbunden. Du bekommst hier Signale mit Ja/Nein-Knöpfen.\n"
                              "Befehle: /stats  /trend  /status  /journal  /update  /hilfe")
                    log("Telegram verbunden.")

    def send(self, text, buttons=None):
        p = {"chat_id": self.cfg["chat_id"], "text": text}
        if buttons:
            p["reply_markup"] = {"inline_keyboard": [buttons]}
        return self._call("sendMessage", p)["result"]["message_id"]

    def edit(self, msg_id, text):
        try:
            self._call("editMessageText", {"chat_id": self.cfg["chat_id"], "message_id": msg_id, "text": text})
        except Exception:
            pass

    def ask(self, text, timeout_s):
        mid = self.send(text, [{"text": "✅ Ja, nehmen", "callback_data": "ja"},
                               {"text": "❌ Nein", "callback_data": "nein"}])
        end = time.time() + timeout_s
        while time.time() < end:
            for u in self.updates(wait=int(min(25, max(1, end - time.time())))):
                cq = u.get("callback_query")
                if cq and cq.get("message", {}).get("message_id") == mid and \
                        cq.get("message", {}).get("chat", {}).get("id", self.cfg["chat_id"]) == self.cfg["chat_id"]:
                    try:
                        self._call("answerCallbackQuery", {"callback_query_id": cq["id"]})
                    except Exception:
                        pass
                    dec = "angenommen" if cq["data"] == "ja" else "abgelehnt"
                    self.edit(mid, text + f"\n\n➡️ {dec}")
                    return dec
                self.handle(u)
        self.edit(mid, text + "\n\n⏱ keine Antwort – wird trotzdem bewertet, das Ergebnis kommt hier")
        return "keine Antwort"

    def send_file(self, path, caption=""):
        import uuid
        b = uuid.uuid4().hex
        body = b"".join([
            f'--{b}\r\nContent-Disposition: form-data; name="chat_id"\r\n\r\n{self.cfg["chat_id"]}\r\n'.encode(),
            f'--{b}\r\nContent-Disposition: form-data; name="caption"\r\n\r\n{caption}\r\n'.encode(),
            f'--{b}\r\nContent-Disposition: form-data; name="document"; filename="{os.path.basename(path)}"\r\n'
            f'Content-Type: text/csv\r\n\r\n'.encode(), open(path, "rb").read(), f"\r\n--{b}--\r\n".encode()])
        req = urllib.request.Request(f"https://api.telegram.org/bot{self.token}/sendDocument", data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={b}"})
        urllib.request.urlopen(req, timeout=60)

    def handle(self, u):
        m = u.get("message")
        if not m or m.get("chat", {}).get("id") != self.cfg.get("chat_id"):
            return                                   # nur dein eigener Chat darf Befehle geben
        t = m.get("text", "")
        if t.startswith("/status"):
            self.send(summary(load_journal(), quiet=True))
        elif t.startswith("/journal"):
            if os.path.exists(JOURNAL):
                self.send_file(JOURNAL, "Journal – leite es an Claude weiter, um die Strategie zu verbessern")
            else:
                self.send("Noch keine Trades im Journal.")
            if os.path.exists(TREND_JOURNAL):
                self.send_file(TREND_JOURNAL, "Trendfolge-Journal")
        elif t.startswith("/simulation"):
            self.send(simulation_report(load_journal(), load_trend()))
        elif t.startswith("/schutz"):
            arg = t.split()[1].lower() if len(t.split()) > 1 else ""
            if arg in ("an", "on", "ein"):
                GUARD["on"] = True
            elif arg in ("aus", "off"):
                GUARD["on"] = False
            self.send(guard_report(load_journal(), load_trend()))
        elif t.startswith("/trend"):
            self.send(trend_report(load_trend(), load_journal()))
        elif t.startswith("/auto"):
            arg = t.split()[1].lower() if len(t.split()) > 1 else ""
            if arg in ("an", "on", "ein"):
                AUTO["on"] = True
            elif arg in ("aus", "off"):
                AUTO["on"] = False
            STATE_REF["auto"] = AUTO["on"]
            self.send("🤖 Auto-Modus AN: Ich buche jedes BTC-Signal selbst aufs Papierkonto, ohne zu fragen."
                      if AUTO["on"] else "🙋 Auto-Modus AUS: Ich frage dich wieder bei jedem BTC-Signal.")
        elif t.startswith("/stats"):
            self.send(stats(load_journal()) + ("\n\n" + trend_line(load_trend()) + "\nMehr dazu: /trend" if TREND["on"] else ""))
        elif t.startswith("/bericht"):
            self.send(weekly_report(load_journal()))
        elif t.startswith("/version"):
            self.send(f"Bot-Version {VERSION}")
        elif t.startswith("/update"):
            self.send(do_update())
            if RESTART["now"]:
                self.restart()
        elif t.startswith("/rollback"):
            self.send(do_rollback())
            if RESTART["now"]:
                self.restart()
        elif t.startswith("/hilfe") or t.startswith("/help"):
            self.send("/stats – Statistik: Trefferquote, R, Kontostand\n/trend – Trendfolge und Vergleich mit deiner Strategie\n/simulation – 10.000 mögliche Kontoverläufe\n/schutz – Schutzregeln, /schutz an | /schutz aus zum Umschalten\n/status – Kurzüberblick\n/journal – Trade-Liste als Datei\n"
                      "/bericht – Auswertung mit Vorschlägen\n/auto an | /auto aus – selbst handeln oder fragen\n/version – installierte Version\n/update – neueste Version holen\n/rollback – vorherige Version")

    def restart(self):
        try:   # Befehl bestätigen, damit er nach dem Neustart nicht nochmal ausgeführt wird
            self._call("getUpdates", {"offset": self.offset, "timeout": 0}, timeout=15)
        except Exception:
            pass
        log("Neustart nach Update ...")
        os._exit(3)   # der Dienst (systemd) bzw. start.bat startet den Bot neu


RESTART = {"now": False}
STATE_REF = {}


def _http_get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "lsr-paperbot", "Cache-Control": "no-cache"})
    return urllib.request.urlopen(req, timeout=30).read()


def do_update():
    """Neue Version aus GitHub holen, im Selbsttest prüfen, Backup anlegen, einspielen."""
    import shutil, subprocess, tempfile
    if not os.path.exists(UPDATE_FILE):
        return "❌ Kein Update-Ort eingerichtet (update.json fehlt)."
    u = json.load(open(UPDATE_FILE, encoding="utf-8"))
    repo, branch = u.get("repo", "").strip(), u.get("branch", "main")
    if not repo or "/" not in repo:
        return "❌ In update.json fehlt das GitHub-Repo (Name/lsr-bot)."
    tmp = tempfile.mkdtemp(prefix="lsr_upd_")
    try:
        for f in CODE_FILES:
            data = _http_get(f"https://raw.githubusercontent.com/{repo}/{branch}/{f}?t={int(time.time())}")
            open(os.path.join(tmp, f), "wb").write(data)
        same = all(os.path.exists(os.path.join(HERE, f)) and
                   open(os.path.join(tmp, f), "rb").read() == open(os.path.join(HERE, f), "rb").read()
                   for f in CODE_FILES)
        if same:
            return f"✅ Du hast schon die neueste Version ({VERSION})."
        test = subprocess.run([sys.executable, os.path.join(tmp, "paperbot.py"), "--selftest"],
                              capture_output=True, text=True, timeout=240, cwd=tmp)
        if test.returncode != 0 or "SELFTEST OK" not in test.stdout:
            err = (test.stdout + test.stderr).strip().splitlines()[-3:]
            return "❌ Neue Version hat den Selbsttest nicht bestanden, nichts geändert.\n" + "\n".join(err)
        new_ver = [l for l in test.stdout.splitlines() if l.startswith("SELFTEST OK")][0].split()[-1]
        os.makedirs(BACKUP_DIR, exist_ok=True)
        for f in CODE_FILES:
            if os.path.exists(os.path.join(HERE, f)):
                shutil.copy2(os.path.join(HERE, f), os.path.join(BACKUP_DIR, f))
        for f in CODE_FILES:
            shutil.copy2(os.path.join(tmp, f), os.path.join(HERE, f))
        RESTART["now"] = True
        return f"✅ Update {VERSION} → {new_ver} installiert. Journal bleibt erhalten. Neustart in wenigen Sekunden ..."
    except Exception as e:
        return f"❌ Update fehlgeschlagen, nichts geändert: {e}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def do_rollback():
    import shutil
    if not all(os.path.exists(os.path.join(BACKUP_DIR, f)) for f in ["engine.py", "paperbot.py"]):
        return "❌ Keine vorherige Version gespeichert."
    for f in CODE_FILES:
        if os.path.exists(os.path.join(BACKUP_DIR, f)):
            shutil.copy2(os.path.join(BACKUP_DIR, f), os.path.join(HERE, f))
    RESTART["now"] = True
    return "↩️ Vorherige Version wiederhergestellt. Neustart in wenigen Sekunden ..."


TG = None


def log(msg):
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def fetch(symbol, bars=2000, interval="5m"):
    out, end = [], None
    while len(out) < bars:
        q = f"?symbol={symbol}&interval={interval}&limit=1000" + (f"&endTime={end}" if end else "")
        last_err = None
        for base in API:
            try:
                req = urllib.request.Request(base + q, headers={"User-Agent": "lsr-paperbot"})
                rows = json.load(urllib.request.urlopen(req, timeout=20))
                break
            except Exception as e:  # nächste Adresse versuchen
                last_err = e
        else:
            raise RuntimeError(f"Keine Kursdaten: {last_err}")
        if not rows:
            break
        out = rows + out
        end = rows[0][0] - 1
    df = pd.DataFrame([r[:7] for r in out], columns=["t", "open", "high", "low", "close", "v", "ct"])
    df = df.drop_duplicates("t")
    now_ms = int(time.time() * 1000)
    df = df[df.ct < now_ms]                      # nur geschlossene Kerzen
    df.index = pd.to_datetime(df.t, unit="ms", utc=True)
    return df[["open", "high", "low", "close"]].astype(float)


def signal(df, **over):
    c = dict(CFG, **over)
    d = prep(df, "btc")
    n = len(d["c"])
    if c["bias"] == "beide":
        b = np.zeros(n, np.int64)
    elif c["bias"] == "auto":
        b = d["bias_mid"]
    else:
        b = np.where(d["bias_mid"] == d["bias_trend"], d["bias_mid"], 9).astype(np.int64)
    _, _, _, op, _ = run(d["o"], d["h"], d["l"], d["c"], d["atr"], d["hiL"], d["loL"], b, d["kz"],
                      np.array(c["levels"], np.bool_), c["pivLen"], c["legLen"], c["sweepWin"],
                      c["useBOS"], c["useIFVG"], c["fibMode"], c["fibLvl"], c["minRev"],
                      c["useFVG"], c["useEQ"], c["useBB"], c["useOB"], 0, c["minConf"], c["entryWin"],
                      c["slBufATR"], c["minRR"], c["minRR"], 0.0, bool(c["killzones"]), c["beR"])
    tdir, tbar = int(op[0]), int(op[1])
    if tdir != 0 and tbar == n - 1:              # Signal auf der zuletzt geschlossenen Kerze
        sig = dict(side="LONG" if tdir == 1 else "SHORT", entry=op[2], sl=op[3], tp=op[4],
                   time=str(d["t"][-1]))
        sig.update(describe(d["t"][-1], tdir, int(op[5]), int(op[6]), int(op[7])))
        return sig
    return None


def describe(ts, tdir, sw, rv, cf):
    """Merkmale eines Signals in Worten (für Journal, Note und Wochenbericht)."""
    ny = pd.Timestamp(ts).tz_convert("America/New_York")
    hm = ny.hour * 60 + ny.minute
    kz = "London" if 120 <= hm < 300 else "New York" if 510 <= hm < 660 else "außerhalb"
    levels = "+".join(n for k, n in LEVEL_NAMES.items() if sw & (1 << k))
    rev = "+".join(n for b, n in [(1, "BOS"), (2, "iFVG"), (4, "Fib79")] if rv & b)
    conf = "+".join(n for b, n in [(1, "FVG"), (2, "Equilibrium"), (4, "Order Block"), (8, "Breaker")] if cf & b)
    return dict(killzone=kz, levels=levels, reversal=rev, confluences=conf, side_dir=tdir)


def features(sig):
    f = {"Richtung: " + ("Long" if sig["side"] == "LONG" else "Short"), "Killzone: " + sig["killzone"]}
    f |= {"Level: " + x for x in sig["levels"].split("+") if x}
    confs = [x for x in sig["confluences"].split("+") if x]
    f.add("Confluences: " + ("1" if len(confs) <= 1 else "2+"))
    f |= {"Confluence: " + x for x in confs}
    return f


def note_for(sig):
    """Note 1–10 aus den bisherigen Ergebnissen (score_table.json). Vorläufig, siehe oos_check."""
    try:
        st = json.load(open(SCORE_FILE, encoding="utf-8"))
        raw = sum(st["table"][x]["w"] for x in features(sig) if x in st["table"])
        return int(np.clip(round(1 + 9 * (raw - st["lo"]) / (st["hi"] - st["lo"])), 1, 10))
    except Exception:
        return ""


def ask(sig):
    """Telegram (falls eingerichtet), sonst Popup. Gibt 'angenommen', 'abgelehnt' oder 'keine Antwort' zurück."""
    txt = (f"{sig['side']} {sig['symbol']}\n\nEntry  {fmt(sig['entry'])}\nStop   {fmt(sig['sl'])}\n"
           f"Ziel   {fmt(sig['tp'])}\n\n"
           f"Note   {sig.get('note', '?')}/10 (vorläufig, noch nicht verlässlich)\n"
           f"Sweep: {sig.get('levels') or '?'} · Killzone: {sig.get('killzone', '?')}\n"
           f"Confluence: {sig.get('confluences') or '?'}\n\nPapertrade nehmen?")
    if TG and TG.on:
        try:
            return TG.ask("🔔 SIGNAL " + txt, CFG["popup_timeout_min"] * 60)
        except Exception as e:
            log(f"Telegram-Fehler ({e}), nutze Popup am PC")
    if sys.platform != "win32" and not os.environ.get("DISPLAY"):
        log("Kein Bildschirm und kein Telegram – Signal als 'keine Antwort' gebucht")
        return "keine Antwort"
    try:
        import tkinter as tk
        res = {"v": "keine Antwort"}
        root = tk.Tk(); root.title("LSR Paper-Bot – Signal"); root.attributes("-topmost", True)
        tk.Label(root, text=txt, font=("Consolas", 13), justify="left", padx=20, pady=15).pack()
        f = tk.Frame(root); f.pack(pady=10)
        def pick(v):
            res["v"] = v; root.destroy()
        tk.Button(f, text="Ja, nehmen", width=14, command=lambda: pick("angenommen")).pack(side="left", padx=8)
        tk.Button(f, text="Nein", width=14, command=lambda: pick("abgelehnt")).pack(side="left", padx=8)
        root.after(CFG["popup_timeout_min"] * 60 * 1000, root.destroy)
        try:
            import winsound; winsound.MessageBeep()
        except Exception:
            pass
        root.mainloop()
        return res["v"]
    except Exception as e:
        log(f"Popup nicht möglich ({e}), frage im Terminal")
        a = input(txt + " [j/n] ").strip().lower()
        return "angenommen" if a.startswith("j") else "abgelehnt"


def load_journal():
    if not os.path.exists(JOURNAL):
        return []
    with open(JOURNAL, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_journal(rows):
    with open(JOURNAL, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)


def balance(rows):
    return CFG["start_balance"] + sum(float(r["pnl_usd"] or 0) for r in rows if r["decision"] in TAKEN)


def simulate(side, e, risk, after, tp_r, be_r):
    """Ein Ausstieg durchgerechnet: Ergebnis in R oder None (noch offen). SL zuerst geprüft (vorsichtig)."""
    sl, tp, moved = e - side * risk, e + side * tp_r * risk, False
    for _, k in after.iterrows():
        hit_sl = k.low <= sl if side == 1 else k.high >= sl
        hit_tp = k.high >= tp if side == 1 else k.low <= tp
        if hit_sl:
            return 0.0 if moved else -1.0
        if hit_tp:
            return tp_r
        if be_r > 0 and not moved and ((k.high - e) if side == 1 else (e - k.low)) >= be_r * risk:
            sl, moved = e, True
    return None


def update_variants(r, after):
    try:
        v = json.loads(r.get("varianten") or "{}")
    except Exception:
        v = {}
    if v and all(x != "offen" for x in v.values()):
        return
    side = 1 if r["side"] == "LONG" else -1
    e, risk = float(r["entry"]), float(r["risk_per_unit"])
    for name, (tp_r, be_r) in EXIT_VARIANTS.items():
        if v.get(name, "offen") == "offen":
            res = simulate(side, e, risk, after, tp_r, be_r)
            v[name] = "offen" if res is None else f"{res:+.2f}"
    r["varianten"] = json.dumps(v)


def reopen_old_be(r, df):
    """Bis v2.8 galt der Einstands-Stop rückwirkend und konnte Trades zu früh als BE beenden. Solche
    Zeilen (be_moved nur "ja", ohne Zeitpunkt) werden neu bewertet, solange die Kerzen noch da sind."""
    if r["be_moved"] != "ja" or r["status"] not in ("BE", "offen") or df is None \
            or df.index[0] > pd.Timestamp(r["signal_time_utc"]):
        return
    side = 1 if r["side"] == "LONG" else -1
    r.update(status="offen", exit_time_utc="", exit_price="", r="", pnl_usd="", be_moved="nein",
             sl=fmt(float(r["entry"]) - side * float(r["risk_per_unit"])))


def update_open(rows, data):
    """Offene Trades (live, abgelehnt und Schatten) gegen die neuen Kerzen prüfen."""
    for r in rows:
        reopen_old_be(r, data.get(r.get("symbol") or "BTCUSDT"))
        if r["status"] != "offen":
            if '"offen"' in (r.get("varianten") or "") or (r["status"] in ("TP", "SL", "BE") and not r.get("varianten")):
                df = data.get(r.get("symbol") or "BTCUSDT")
                if df is not None:
                    update_variants(r, df[df.index > pd.Timestamp(r["signal_time_utc"])])
            continue
        sym = r.get("symbol") or "BTCUSDT"
        df = data.get(sym)
        if df is None:
            continue
        side = 1 if r["side"] == "LONG" else -1
        e, sl, tp = float(r["entry"]), float(r["sl"]), float(r["tp"])
        orig_risk = float(r["risk_per_unit"])
        after = df[df.index > pd.Timestamp(r["signal_time_utc"])]
        update_variants(r, after)
        moved = r["be_moved"].startswith("ja")
        if moved and len(r["be_moved"]) > 3:   # "ja <Zeit>": Der Einstands-Stop gilt erst für Kerzen danach
            after = after[after.index > pd.Timestamp(r["be_moved"][3:])]
        for ts, k in after.iterrows():
            hit_sl = k.low <= sl if side == 1 else k.high >= sl
            hit_tp = k.high >= tp if side == 1 else k.low <= tp
            if hit_sl or hit_tp:
                px = sl if hit_sl else tp
                rr = (px - e) * side / orig_risk
                r.update(status="SL" if hit_sl and not moved else ("BE" if hit_sl else "TP"),
                         exit_time_utc=str(ts), exit_price=fmt(px), r=f"{rr:.2f}",
                         pnl_usd=f"{rr * float(r['risk_usd']):.2f}" if r["decision"] in TAKEN else "0")
                log(f"Trade {r['id']} {sym} ({r['side']}, {r['decision']}) beendet: {r['status']} {rr:+.2f}R")
                if (r.get("mode") or "live") == "live" and (r["decision"] not in ("auto", "pause") or CFG["notify_trades"]):
                    how = {"angenommen": "dein Papertrade", "abgelehnt": "abgelehnt – wäre gewesen",
                           "keine Antwort": "keine Antwort – wäre gewesen"}.get(r["decision"], r["decision"])
                    notify(f"{'🟢' if rr > 0 else '🔴' if rr < 0 else '⚪'} Trade {r['id']} {sym} {r['side']} "
                           f"({how}): {r['status']} {rr:+.2f}R")
                break
            if CFG["beR"] > 0 and not moved:
                fav = (k.high - e) if side == 1 else (e - k.low)
                if fav >= CFG["beR"] * orig_risk:
                    sl, moved = e, True
                    r["sl"] = fmt(e); r["be_moved"] = f"ja {ts}"
    return rows


def notify(text):
    if TG and TG.on:
        try:
            TG.send(text)
        except Exception as e:
            log(f"Telegram-Fehler: {e}")


def _stat(rs):
    done = [r for r in rs if r["status"] in ("TP", "SL", "BE")]
    if not done:
        return None
    w = sum(r["status"] == "TP" for r in done)
    return f"{len(done)} abgeschlossen, {100 * w / len(done):.0f}% Gewinner, Ø {np.mean([float(r['r']) for r in done]):+.2f}R"


def summary(rows, quiet=False):
    lines = []
    live = [r for r in rows if (r.get("mode") or "live") == "live"]
    for dec, label in [("auto", "Automatisch vom Bot"), ("angenommen", "Angenommen"), ("abgelehnt", "Abgelehnt"),
                       ("keine Antwort", "Keine Antwort (nur bewertet)"), ("pause", "Schutzpause (nur bewertet)")]:
        st = _stat([r for r in live if r["decision"] == dec])
        if st:
            lines.append(f"{label}: {st}")
    shadow = [r for r in rows if r.get("mode") == "schatten"]
    if shadow:
        lines.append("Schattenmodus (nur protokolliert):")
        groups = {}
        for r in shadow:
            groups.setdefault(r.get("reason") or "?", []).append(r)
        for k, rs in sorted(groups.items()):
            st = _stat(rs)
            lines.append(f"  {k}: {st or str(len(rs)) + ' offen'}")
    open_n = sum(r["status"] == "offen" and r["decision"] in TAKEN for r in rows)
    lines.append(f"Offene Trades: {open_n}")
    lines.append(f"Papierkonto: {balance(rows):.2f} USDT")
    if not quiet:
        for x in lines:
            log(x)
    return "\n".join(lines)


def add_row(rows, sym, mode, reason, sig, dec):
    risk_usd = balance(rows) * CFG["risk_pct"] / 100 * guard_lsr(rows)[1] if mode == "live" else 0
    rows.append(dict(id=len(rows) + 1, symbol=sym, mode=mode, reason=reason, signal_time_utc=sig["time"],
                     side=sig["side"], entry=fmt(sig["entry"]), sl=fmt(sig["sl"]), tp=fmt(sig["tp"]),
                     risk_usd=f"{risk_usd:.2f}", decision=dec, status="offen", exit_time_utc="",
                     exit_price="", r="", pnl_usd="", be_moved="nein",
                     risk_per_unit=f"{abs(sig['entry'] - sig['sl']):.8f}",
                     killzone=sig.get("killzone", ""), levels=sig.get("levels", ""),
                     reversal=sig.get("reversal", ""), confluences=sig.get("confluences", ""),
                     note=sig.get("note", "")))


def step(state):
    syms = CFG["live_symbols"] + (CFG["shadow_symbols"] if CFG["shadow"] else [])
    data = {}
    for sym in syms:
        try:
            data[sym] = fetch(sym)
        except Exception as e:
            log(f"{sym}: keine Daten ({e})")
    live_ok = all(sym in data for sym in CFG["live_symbols"])
    fails = 0 if live_ok else state.get("data_fails", 0) + 1
    if fails == 3:
        notify("⚠️ Seit 15 Minuten keine Kursdaten von Binance. Ich versuche es weiter und melde mich, wenn es wieder geht.")
    if live_ok and state.get("data_fails", 0) >= 3:
        notify("✅ Kursdaten kommen wieder an, alles läuft.")
    state["data_fails"] = fails
    rows = update_open(load_journal(), data)
    last_bars = state.setdefault("last_bars", {})
    for sym, df in data.items():
        last = str(df.index[-1])
        if last_bars.get(sym) == last:
            continue
        last_bars[sym] = last
        live = sym in CFG["live_symbols"]
        sig = signal(df)
        if sig:
            sig["note"] = note_for(sig)
        if sig and live:
            sig["symbol"] = sym
            log(f"SIGNAL {sym} {sig['side']} Entry {fmt(sig['entry'])} SL {fmt(sig['sl'])} TP {fmt(sig['tp'])}")
            if guard_lsr(rows)[0]:
                dec = "pause"
            elif AUTO["on"]:
                dec = "auto"
                if CFG["notify_trades"]:
                    notify(f"🤖 Auto-Papertrade {sym} {sig['side']} @ {fmt(sig['entry'])} (SL {fmt(sig['sl'])}, TP {fmt(sig['tp'])})")
            else:
                dec = ask(sig)
            add_row(rows, sym, "live", "", sig, dec)
            log(f"Gebucht als: {dec}")
        elif sig:
            add_row(rows, sym, "schatten", "anderer Markt", sig, "schatten")
            log(f"Schatten: {sym} {sig['side']} (anderer Markt)")
        elif live and CFG["shadow"]:
            hits = []
            for reason, over in SHADOW_VARIANTS.items():
                s2 = signal(df, **over)
                if s2:
                    hits.append((reason, s2))
            if hits:
                reason = " / ".join(h[0] for h in hits)
                hits[0][1]["note"] = note_for(hits[0][1])
                add_row(rows, sym, "schatten", reason, hits[0][1], "schatten")
                log(f"Schatten: {sym} {hits[0][1]['side']} ({reason})")
    save_journal(rows)
    return state


def _grp(rows, key):
    out = {}
    for r in rows:
        for v in ((r.get(key) or "?").split("+") if key in ("levels", "confluences") else [r.get(key) or "?"]):
            out.setdefault(v, []).append(r)
    return out


def _line(name, rs):
    w = sum(r["status"] == "TP" for r in rs)
    return f"{name}: {len(rs)} · {100 * w / len(rs):.0f}% Gew. · Ø {np.mean([float(r['r']) for r in rs]):+.2f}R"


def stats(rows):
    """/stats: Kennzahlen auf einen Blick. Keine Gewinn-Prozentzahl pro Trade, solange die Note nichts vorhersagt."""
    done = [r for r in rows if r["status"] in ("TP", "SL", "BE") and r.get("r")]
    taken = [r for r in done if (r.get("mode") or "live") == "live" and r["decision"] in TAKEN]
    n_open = sum(1 for r in rows if r["status"] == "offen" and (r.get("mode") or "live") == "live")
    bal = balance(rows)
    L = [f"📈 Statistik (Bot {VERSION})",
         f"Papierkonto: {bal:.2f} USDT ({100 * (bal / CFG['start_balance'] - 1):+.1f} % seit Start)",
         f"Offene Trades: {n_open}"]
    if not taken:
        L.append("\nNoch keine abgeschlossenen Bot-Trades.")
    else:
        rs = [float(r["r"]) for r in taken]
        w = sum(r["status"] == "TP" for r in taken); be = sum(r["status"] == "BE" for r in taken)
        eq = np.cumsum(rs); dd = float(np.max(np.maximum.accumulate(np.concatenate([[0], eq]))[1:] - eq)) if rs else 0
        streak = cur = 0
        for x in rs:
            cur = cur + 1 if x < 0 else 0; streak = max(streak, cur)
        L += ["\nBTC-Trades des Bots:",
              f"  Abgeschlossen: {len(taken)}",
              f"  Gewinner (Ziel erreicht): {100 * w / len(taken):.0f} %",
              f"  Einstand (±0): {100 * be / len(taken):.0f} %",
              f"  Nicht verloren (Gewinn + Einstand): {100 * (w + be) / len(taken):.0f} %",
              f"  Ø pro Trade: {np.mean(rs):+.2f}R · Summe: {sum(rs):+.1f}R",
              f"  Größter Rückgang: {dd:.1f}R · längste Verlustserie: {streak}"]
        week_ago = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7)
        rec = [r for r in taken if r.get("exit_time_utc") and pd.Timestamp(r["exit_time_utc"]) >= week_ago]
        if rec:
            L.append("  " + _line("Letzte 7 Tage", rec))
        g = _grp([r for r in taken if r.get("killzone")], "killzone")
        if g:
            L.append("\nNach Uhrzeit (Killzone):")
            L += ["  " + _line(k, v) for k, v in sorted(g.items(), key=lambda x: -len(x[1]))]
    var_res = {}
    for r in done:
        if (r.get("symbol") or "BTCUSDT") != "BTCUSDT":
            continue
        try:
            for k2, x in json.loads(r.get("varianten") or "{}").items():
                if x not in ("offen", "?"):
                    var_res.setdefault(k2, []).append(float(x))
        except Exception:
            pass
    if var_res:
        L.append("\nAusstiegs-Varianten (alle BTC-Signale):")
        for k2 in EXIT_VARIANTS:
            xs = var_res.get(k2, [])
            if xs:
                L.append(f"  {k2}: {len(xs)} · {100 * np.mean([x > 0 for x in xs]):.0f}% Gew. · Ø {np.mean(xs):+.2f}R")
    sh = [r for r in done if r.get("mode") == "schatten"]
    if sh:
        L.append("\nSchatten (nur beobachtet, kein Geld):")
        L += ["  " + _line(k, v) for k, v in sorted(_grp(sh, "reason").items())]
    L += ["\nZum Vergleich, Backtest BTC: 2024–26 im Plus (Ø etwa +0,2R pro Trade), 2020–23 mit denselben Regeln "
          "jedes Jahr im Minus. Die Strategie ist also nicht bewiesen.",
          "Eine Gewinn-Prozentzahl pro Trade zeige ich erst, wenn genug echte Daten beweisen, dass sie stimmt."]
    if len(taken) < 30:
        L.append(f"Hinweis: {len(taken)} Trades sind noch wenig, aussagekräftig wird es ab etwa 30–50.")
    return "\n".join(L)


def weekly_report(rows):
    """Auswertung aus dem Journal (live + Schatten). Ändert NICHTS am Bot – nur Vorschläge."""
    done = [r for r in rows if r["status"] in ("TP", "SL", "BE") and r.get("r")]
    week_ago = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7)
    recent = [r for r in done if r.get("exit_time_utc") and pd.Timestamp(r["exit_time_utc"]) >= week_ago]
    L = [f"📊 Wochenbericht (Bot {VERSION})", f"Diese Woche abgeschlossen: {len(recent)} · insgesamt: {len(done)}"]
    if not done:
        return "\n".join(L + ["Noch keine abgeschlossenen Trades – nächste Woche mehr."])
    live = [r for r in done if (r.get("mode") or "live") == "live"]
    autos = [r for r in live if r["decision"] == "auto"]
    acc = [r for r in live if r["decision"] == "angenommen"]
    dec = [r for r in live if r["decision"] == "abgelehnt"]
    nores = [r for r in live if r["decision"] == "keine Antwort"]
    paused = [r for r in live if r["decision"] == "pause"]
    sh = [r for r in done if r.get("mode") == "schatten"]
    L.append("\nLive (BTC):")
    L += ["  " + _line("Automatisch vom Bot", autos)] if autos else []
    L += ["  " + _line("Angenommen", acc)] if acc else []
    L += ["  " + _line("Abgelehnt", dec)] if dec else []
    L += ["  " + _line("Keine Antwort (nur bewertet)", nores)] if nores else []
    L += ["  " + _line("Schutzpause (nur bewertet)", paused)] if paused else []
    if live:
        L.append("  " + _line("Alle BTC-Signale zusammen", live))
    if sh:
        L.append("\nSchatten:")
        for k, rs in sorted(_grp(sh, "reason").items()):
            L.append("  " + _line(k, rs))
    btc = [r for r in done if (r.get("symbol") or "BTCUSDT") == "BTCUSDT" and r.get("killzone")]
    for key, title in [("killzone", "Killzone"), ("levels", "Gesweeptes Level"), ("confluences", "Confluence")]:
        g = _grp(btc, key)
        if g:
            L.append(f"\nNach {title} (BTC, live+Schatten):")
            L += ["  " + _line(k, rs) for k, rs in sorted(g.items(), key=lambda x: -len(x[1]))[:5]]
    noted = [r for r in btc if str(r.get("note", "")).isdigit()]
    hi = [r for r in noted if int(r["note"]) >= 7]; lo = [r for r in noted if int(r["note"]) <= 4]
    if len(hi) >= 5 and len(lo) >= 5:
        L.append("\nTaugt die Note?")
        L += ["  " + _line("Note 7–10", hi), "  " + _line("Note 1–4", lo)]
    var_res = {}
    for r in btc:
        try:
            for k2, x in json.loads(r.get("varianten") or "{}").items():
                if x not in ("offen", "?"):
                    var_res.setdefault(k2, []).append(float(x))
        except Exception:
            pass
    if var_res:
        L.append("\nAusstiegs-Varianten (BTC, gleiche Trades, festes Ziel statt Liquiditäts-Level):")
        for k2 in EXIT_VARIANTS:
            xs = var_res.get(k2, [])
            if xs:
                L.append(f"  {k2}: {len(xs)} · {100 * np.mean([x > 0 for x in xs]):.0f}% Gew. · Ø {np.mean(xs):+.2f}R")
    # Vorschläge – nur mit genug Daten, wirksam erst nach deinem OK + /update
    S, MIN = [], 20
    base = np.mean([float(r["r"]) for r in live]) if live else 0.0
    for k, rs in _grp(sh, "reason").items():
        a = np.mean([float(r["r"]) for r in rs])
        if len(rs) >= MIN and a > max(0.15, base):
            S.append(f"Schatten „{k}“ läuft gut ({len(rs)} Trades, Ø {a:+.2f}R) → testweise live schalten?")
    for key in ("killzone", "levels", "confluences"):
        for k, rs in _grp(btc, key).items():
            a = np.mean([float(r["r"]) for r in rs])
            if len(rs) >= MIN and a < -0.25:
                S.append(f"{k} ist schwach ({len(rs)} Trades, Ø {a:+.2f}R) → herausfiltern?")
    if len(acc) >= 10 and len(dec) >= 10:
        a1 = np.mean([float(r["r"]) for r in acc]); a2 = np.mean([float(r["r"]) for r in dec])
        if a2 > a1 + 0.2:
            S.append(f"Deine abgelehnten Signale liefen besser (Ø {a2:+.2f}R) als die angenommenen (Ø {a1:+.2f}R) – lieber jedes Signal nehmen?")
    if len(hi) >= 15 and len(lo) >= 15:
        d = np.mean([float(r["r"]) for r in hi]) - np.mean([float(r["r"]) for r in lo])
        S.append("Die Note trennt gute von schlechten Setups ✔" if d > 0.3 else "Die Note trennt (noch) nicht – nicht danach richten.")
    L.append("\n💡 Vorschläge:")
    L += [f"  • {x}" for x in S] or [f"  • Noch zu wenig Daten für Vorschläge (ab {MIN} Trades je Gruppe)."]
    L.append("\nNichts wird automatisch geändert. Leite den Bericht an Claude weiter – nach deinem OK kommt die Änderung per /update.")
    return "\n".join(L)


def daily_report(rows, day):
    """Tagesbericht um 21 Uhr – kommt IMMER, damit du siehst, dass der Bot lebt."""
    done = [r for r in rows if r["status"] in ("TP", "SL", "BE") and r.get("exit_time_utc")
            and pd.Timestamp(r["exit_time_utc"]).tz_convert("Europe/Berlin").date() == day]
    if not done:
        n_open = sum(r["status"] == "offen" for r in rows)
        return (f"💚 Bot läuft ({day:%d.%m.}). Heute nichts abgeschlossen, {n_open} offen. "
                f"Papierkonto: {balance(rows):.2f} USDT")
    live = [r for r in done if (r.get("mode") or "live") == "live"]
    sh = [r for r in done if r.get("mode") == "schatten"]
    L = [f"💚 Tagesbericht {day:%d.%m.} – Bot läuft"]
    if live:
        L.append(_line("BTC-Trades", live))
    if sh:
        L.append(_line("Schatten", sh))
    L.append(f"Papierkonto: {balance(rows):.2f} USDT")
    return "\n".join(L)


# ─────────────── Schutzregeln ───────────────
def guard(closed, start, now):
    """closed: [(Zeitpunkt, Gewinn in USDT)]. Gibt (Pause?, Risiko-Faktor, Tagesergebnis %, Abstand zum Höchststand %)."""
    now = pd.Timestamp(now).tz_convert("Europe/Berlin")
    closed = sorted((pd.Timestamp(t).tz_convert("Europe/Berlin"), p) for t, p in closed)
    eq = start + np.cumsum([0.0] + [p for t, p in closed if t <= now])
    today = sum(p for t, p in closed if t <= now and t.date() == now.date())
    day_pct = 100 * today / (eq[-1] - today)
    dd_pct = 100 * (1 - eq[-1] / eq.max())
    if not GUARD["on"]:
        return False, 1.0, day_pct, dd_pct
    return day_pct <= -GUARD["day_loss_pct"], GUARD["dd_factor"] if dd_pct >= GUARD["dd_pct"] else 1.0, day_pct, dd_pct


def guard_lsr(rows, now=None):
    return guard([(r["exit_time_utc"], float(r["pnl_usd"] or 0)) for r in rows
                  if r["decision"] in TAKEN and r["exit_time_utc"]], CFG["start_balance"], now or pd.Timestamp.now(tz="UTC"))[:2]


def guard_trend(rows, now=None):
    return guard([(r["exit_time_utc"], float(r["pnl_usd"] or 0)) for r in rows
                  if r["konto"] != "nein" and r["exit_time_utc"]], TREND["start_balance"], now or pd.Timestamp.now(tz="UTC"))[:2]


def guard_notify(state):
    """Meldet einmal, wenn eine Pause beginnt oder das Risiko verkleinert bzw. wieder normal wird."""
    if not GUARD["on"]:
        state.pop("guard", None)
        return
    now = pd.Timestamp.now(tz="Europe/Berlin")
    for name, (paused, factor) in [("BTC-Strategie", guard_lsr(load_journal()))] + \
            ([("Trendfolge", guard_trend(load_trend()))] if TREND["on"] else []):
        old = state.setdefault("guard", {}).setdefault(name, {"pause": "", "factor": 1.0})
        if paused and old["pause"] != str(now.date()):
            old["pause"] = str(now.date())
            notify(f"🛑 {name}: Tagesverlust über {GUARD['day_loss_pct']:g} %. Pause bis Mitternacht. "
                   "Neue Signale werden nur aufgezeichnet, nicht aufs Papierkonto gebucht.")
        if factor != old["factor"]:
            old["factor"] = factor
            notify(f"🛡 {name}: Konto liegt mindestens {GUARD['dd_pct']:g} % unter dem Höchststand. Risiko pro Trade ist jetzt halbiert."
                   if factor < 1 else f"✅ {name}: Konto hat sich erholt, wieder normales Risiko pro Trade.")


def guard_replay(trades, start, risk_pct, use):
    """Papierkonto aus allen Trades neu berechnet, mit (use=True) oder ohne Schutzregeln.
    trades: [(Einstieg, Ausstieg, R)]. Gibt (Endstand, größter Rückgang %, ausgelassen, verkleinert) zurück."""
    bal = peak = start
    worst, day, day_pnl, skipped, reduced, running = 0.0, None, 0.0, 0, 0, []

    def settle(until):
        nonlocal bal, peak, worst, day, day_pnl
        while running and (until is None or running[0][0] <= until):
            t, _, pnl = heapq.heappop(running)
            if t.date() != day:
                day, day_pnl = t.date(), 0.0
            bal += pnl; day_pnl += pnl; peak = max(peak, bal)
            worst = max(worst, 100 * (1 - bal / peak))

    berlin = lambda t: pd.Timestamp(t).tz_convert("Europe/Berlin")
    for k, (t_in, t_out, r) in enumerate(sorted((berlin(x), berlin(y), r) for x, y, r in trades)):
        settle(t_in)
        today = day_pnl if day == t_in.date() else 0.0
        factor = 1.0
        if use and 100 * today / (bal - today) <= -GUARD["day_loss_pct"]:
            skipped += 1
            continue
        if use and 100 * (1 - bal / peak) >= GUARD["dd_pct"]:
            factor = GUARD["dd_factor"]; reduced += 1
        heapq.heappush(running, (t_out, k, r * bal * risk_pct / 100 * factor))
    settle(None)
    return bal, worst, skipped, reduced


def guard_report(rows, trows):
    L = [f"🛡 Schutzregeln: {'AN' if GUARD['on'] else 'AUS (Lernphase, nur Papiergeld)'}",
         f"• Ab {GUARD['day_loss_pct']:g} % Verlust an einem Tag: Pause bis Mitternacht",
         f"• Ab {GUARD['dd_pct']:g} % unter dem Höchststand: halbes Risiko pro Trade"]
    a = [(r["signal_time_utc"], r["exit_time_utc"], float(r["r"])) for r in rows
         if (r.get("mode") or "live") == "live" and r["decision"] in TAKEN + ("pause",) and r["exit_time_utc"] and r.get("r")]
    b = [(r["signal_time_utc"], r["exit_time_utc"], float(r["r"])) for r in trows if r["exit_time_utc"] and r.get("r")]
    for name, tr, start, risk, (paused, factor) in [
            ("BTC-Strategie", a, CFG["start_balance"], CFG["risk_pct"], guard_lsr(rows)),
            ("Trendfolge", b, TREND["start_balance"], TREND["risk_pct"], guard_trend(trows))]:
        L.append(f"\n{name}:")
        if GUARD["on"]:
            L.append("  Gerade: " + ("🛑 Pause bis Mitternacht" if paused else "keine Pause") +
                     (", halbes Risiko" if factor < 1 else ", normales Risiko"))
        if not tr:
            L.append("  Noch keine abgeschlossenen Trades")
            continue
        for label, use in [("Ohne Regeln", False), ("Mit Regeln", True)]:
            bal, worst, skipped, reduced = guard_replay(tr, start, risk, use)
            L.append(f"  {label}: {bal:.2f} USDT, größter Rückgang {worst:.1f} %" +
                     (f" ({skipped} Trades ausgelassen, {reduced} mit halbem Risiko)" if use else ""))
    L += ["\nBeides ist aus allen abgeschlossenen Trades nachgerechnet, egal ob die Regeln an oder aus sind.",
          "Umschalten: /schutz an oder /schutz aus. Vor echtem Geld gehören die Regeln wieder an."]
    return "\n".join(L)


# ─────────────── Simulation ───────────────
def simulate_paths(units, per_year, risk_pct, seed=None):
    """10.000 mögliche Jahre: zufällig gezogene echte Zeiträume (Ergebnis in R) hintereinander."""
    rng = np.random.default_rng(seed)
    draws = rng.choice(np.asarray(units, float), size=(SIM["paths"], per_year))
    eq = np.cumprod(np.maximum(1 + draws * risk_pct / 100, 0.0), axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((len(eq), 1)), eq], axis=1), axis=1)[:, 1:]
    return eq[:, -1] - 1, (1 - eq / peak).max(axis=1)


def own_weeks(done, first, now):
    """Wochensummen in R aus den eigenen Trades, oder None, solange es zu wenige sind."""
    if len(done) < SIM["min_trades"]:
        return None
    n = int((now - first) / pd.Timedelta(days=7))
    if n < SIM["min_weeks"]:
        return None
    w = np.zeros(n)
    for t, r in done:
        k = int((t - first) / pd.Timedelta(days=7))
        if k < n:
            w[k] += r
    return w


def simulation_report(rows, trows):
    now = pd.Timestamp.now(tz="UTC")
    a = [(pd.Timestamp(r["exit_time_utc"]), float(r["r"]) - TREND["cost"] * float(r["entry"]) / float(r["risk_per_unit"]))
         for r in rows if (r.get("mode") or "live") == "live" and r["status"] in ("TP", "SL", "BE") and r.get("r")]
    b = [(pd.Timestamp(r["exit_time_utc"]), float(r["r"])) for r in trows if r["status"] != "offen"]
    L = [f"🎲 Simulation: {SIM['paths']:,} mögliche Jahre je Strategie".replace(",", ".")]
    for name, done, all_rows, back, years, risk in [
            ("Deine BTC-Strategie", a, rows, SIM_WEEKS_BTC, "2020–26", CFG["risk_pct"]),
            ("Trendfolge", b, trows, SIM_WEEKS_TREND, "2021–26", TREND["risk_pct"])]:
        first = min((pd.Timestamp(r["signal_time_utc"]) for r in all_rows), default=now)
        own = own_weeks(done, first, now)
        end, dd = simulate_paths(back if own is None else own, SIM["weeks"], risk)
        q = lambda x, p: 100 * np.quantile(x, p)
        L += [f"\n{name} ({risk:g} % Risiko pro Trade)",
              f"  Grundlage: Backtest {years}, der Bot hat erst {len(done)} eigene Trades" if own is None
              else f"  Grundlage: {len(done)} eigene Trades des Bots",
              f"  Jahr endet im Plus: {100 * np.mean(end > 0):.0f} % der Verläufe",
              f"  Mittlerer Verlauf: {q(end, .5):+.0f} %",
              f"  Pech (schlechteste 5 %): {q(end, .05):+.0f} % oder weniger",
              f"  Glück (beste 5 %): {q(end, .95):+.0f} % oder mehr",
              f"  Größter Rückgang: meist um {q(dd, .5):.0f} %, mit Pech {q(dd, .95):.0f} % oder mehr"]
    L += ["\nDas ist keine Vorhersage. Die Simulation mischt nur alte Wochen neu. War die Vergangenheit besonders "
          "gut oder schlecht, ist es auch das Ergebnis. Bei der Trendfolge ist es eher zu optimistisch, weil sie "
          "nach diesen Daten ausgesucht wurde. Schutzregeln sind nicht eingerechnet."]
    return "\n".join(L)


# ─────────────── Trendfolge ───────────────
def load_trend():
    if not os.path.exists(TREND_JOURNAL):
        return []
    with open(TREND_JOURNAL, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_trend(rows):
    tmp = TREND_JOURNAL + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TREND_FIELDS); w.writeheader(); w.writerows(rows)
    os.replace(tmp, TREND_JOURNAL)


def trend_balance(rows):
    return TREND["start_balance"] + sum(float(r["pnl_usd"] or 0) for r in rows)


def trend_close(r, status, when, price):
    side = 1 if r["side"] == "LONG" else -1
    e, risk = float(r["entry"]), float(r["risk_per_unit"])
    gross, cost = (price - e) * side / risk, TREND["cost"] * e / risk
    r.update(status=status, exit_time_utc=str(when), exit_price=f"{price:.10g}", r_brutto=f"{gross:.4f}",
             kosten_r=f"{cost:.4f}", r=f"{gross - cost:.4f}", pnl_usd=f"{(gross - cost) * float(r['risk_usd']):.2f}" if r["konto"] != "nein" else "0",
             letzter_kurs=f"{price:.10g}")


def trend_process(rows, sym, df, last):
    """Alle geschlossenen 4h-Kerzen nach `last` abarbeiten: zuerst Stop, dann Signal am Kerzenschluss.
    Doppeltes Abarbeiten derselben Kerzen (z. B. nach einem Absturz) ändert nichts."""
    c, h, l, o = (df[x].values for x in ("close", "high", "low", "open"))
    ema = lambda n: pd.Series(c).ewm(span=n, adjust=False).mean().values
    up = ema(TREND["fast"]) > ema(TREND["slow"])
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / TREND["atrLen"], adjust=False).mean().values
    bar = pd.Timedelta(hours=4)
    pos = next((r for r in rows if r["symbol"] == sym and r["status"] == "offen"), None)
    seen = {r["signal_time_utc"] for r in rows if r["symbol"] == sym}
    for i in range(max(200, int(df.index.searchsorted(last, side="right"))), len(c)):
        end = df.index[i] + bar
        if pos and df.index[i] >= pd.Timestamp(pos["signal_time_utc"]):
            side, sl = (1 if pos["side"] == "LONG" else -1), float(pos["sl"])
            if (o[i] - sl) * side <= 0:                       # Kurslücke über den Stop hinweg
                trend_close(pos, "SL", df.index[i], o[i]); pos = None
            elif (l[i] <= sl) if side == 1 else (h[i] >= sl):
                trend_close(pos, "SL", end, sl); pos = None
        if up[i] == up[i - 1]:
            continue
        side = 1 if up[i] else -1
        if pos and pos["side"] != ("LONG" if side == 1 else "SHORT"):
            trend_close(pos, "Trendwechsel", end, c[i]); pos = None
        if pos is None and str(end) not in seen and atr[i] > 0:
            risk = TREND["slATR"] * atr[i]
            paused, factor = guard_trend(rows, end)
            pos = dict.fromkeys(TREND_FIELDS, "")
            pos.update(id=len(rows) + 1, symbol=sym, signal_time_utc=str(end), side="LONG" if side == 1 else "SHORT",
                       entry=f"{c[i]:.10g}", sl=f"{c[i] - side * risk:.10g}", risk_per_unit=f"{risk:.10g}",
                       risk_usd=f"{trend_balance(rows) * TREND['risk_pct'] / 100 * factor:.4f}", status="offen",
                       konto="nein" if paused else "ja")
            rows.append(pos); seen.add(str(end))
    if pos:
        pos["letzter_kurs"] = f"{c[-1]:.10g}"


def trend_step(state):
    """Nach jedem 4h-Schluss alle Coins prüfen. Coins ohne neue Daten werden stündlich erneut versucht."""
    now = pd.Timestamp.now(tz="UTC")
    want = now.floor("4h") - pd.Timedelta(hours=4)            # Beginn der letzten geschlossenen Kerze
    last, retry = state.setdefault("trend_last", {}), state.setdefault("trend_retry", {})
    due = [s for s in TREND["symbols"] if (s not in last or pd.Timestamp(last[s]) < want)
           and retry.get(s, 0) <= time.time()]
    if not due:
        return
    rows, new_last = load_trend(), {}
    for sym in due:
        try:
            df = fetch(sym, 1000, "4h")
            if len(df) < 250:
                raise RuntimeError("zu wenige Kerzen")
            newest = df.index[-1]
            if sym in last:
                trend_process(rows, sym, df, pd.Timestamp(last[sym]))
            new_last[sym] = str(newest)                       # erster Start: nur merken, auf neues Kreuz warten
            if newest < want:
                retry[sym] = time.time() + 3600
                if newest < now - pd.Timedelta(days=3):       # Coin wird nicht mehr gehandelt
                    for r in rows:
                        if r["symbol"] == sym and r["status"] == "offen":
                            trend_close(r, "Handel beendet", newest, float(df.close.iloc[-1]))
            else:
                retry.pop(sym, None)
        except Exception as e:
            retry[sym] = time.time() + 3600
            log(f"Trendfolge {sym}: {e}")
    save_trend(rows)
    last.update(new_last)                                     # erst nach dem Speichern weiterschalten
    n_open = sum(r["status"] == "offen" for r in rows)
    log(f"Trendfolge: {len(new_last)}/{len(due)} Coins geprüft, {n_open} Trades offen")


def _open_r(r):
    side = 1 if r["side"] == "LONG" else -1
    return (float(r["letzter_kurs"] or r["entry"]) - float(r["entry"])) * side / float(r["risk_per_unit"])


def trend_line(rows, day=None):
    """Kurzfassung für /stats und Tagesbericht."""
    op = [r for r in rows if r["status"] == "offen"]
    done = [r for r in rows if r["status"] != "offen"]
    if day is not None:
        done = [r for r in done if pd.Timestamp(r["exit_time_utc"]).tz_convert("Europe/Berlin").date() == day]
    txt = f"Trendfolge: {len(done)} abgeschlossen" + (" heute" if day is not None else "")
    if done:
        txt += f" ({sum(float(r['r']) for r in done):+.1f}R)"
    return txt + f", {len(op)} offen ({sum(_open_r(r) for r in op):+.1f}R) · Konto {trend_balance(rows):.2f} USDT"


def trend_report(rows, lsr_rows):
    """/trend: Trendfolge im Detail und fairer Vergleich, beide nach Gebühren."""
    done, op = [r for r in rows if r["status"] != "offen"], [r for r in rows if r["status"] == "offen"]
    bal = trend_balance(rows)
    L = [f"📈 Trendfolge ({len(TREND['symbols'])} Coins, nur Papiergeld)",
         f"Eigenes Papierkonto: {bal:.2f} USDT ({100 * (bal / TREND['start_balance'] - 1):+.1f} %)",
         f"Offen: {len(op)} Trades, zusammen {sum(_open_r(r) for r in op):+.1f}R"]
    if done:
        rs = [float(r["r"]) for r in done]
        eq = np.cumsum([0.0] + rs)
        L += [f"Abgeschlossen: {len(done)} · {100 * np.mean([x > 0 for x in rs]):.0f} % Gewinner",
              f"Ø pro Trade: {np.mean(rs):+.2f}R · Summe: {sum(rs):+.1f}R",
              f"Größter Rückgang: {float(np.max(np.maximum.accumulate(eq) - eq)):.1f}R"]
    else:
        L.append("Noch nichts abgeschlossen. Der Bot wartet je Coin auf den nächsten Trendwechsel.")
    lsr = [r for r in lsr_rows if (r.get("mode") or "live") == "live" and r["status"] in ("TP", "SL", "BE")
           and r["decision"] in TAKEN + ("pause",) and r.get("r")]
    L.append("\nVergleich nach Gebühren (Ø pro Trade):")
    if lsr:
        net = [float(r["r"]) - TREND["cost"] * float(r["entry"]) / float(r["risk_per_unit"]) for r in lsr]
        L.append(f"  Deine Strategie (BTC): {np.mean(net):+.2f}R bei {len(net)} Trades")
    else:
        L.append("  Deine Strategie (BTC): noch keine abgeschlossenen Trades")
    L.append(f"  Trendfolge: {np.mean([float(r['r']) for r in done]):+.2f}R bei {len(done)} Trades" if done
             else "  Trendfolge: noch keine abgeschlossenen Trades")
    L += ["\nWichtig: Verlierer werden schnell geschlossen, Gewinner laufen lange. Am Anfang sieht die Trendfolge "
          "deshalb fast immer schlecht aus. Die Coins bewegen sich oft gemeinsam, darum braucht ein Urteil viele Monate.",
          "Backtest 2024–26: 28 % Gewinner, Ø +0,14R, mit langen Verlustphasen. Nicht bewiesen."]
    return "\n".join(L)


def maybe_weekly(state):
    now = pd.Timestamp.now(tz="Europe/Berlin")
    day = now.date().isoformat()
    if now.hour >= 21 and state.get("last_daily") != day:
        state["last_daily"] = day
        rep = daily_report(load_journal(), now.date())
        if TREND["on"]:
            rep += "\n" + trend_line(load_trend(), now.date())
        if rep:
            log(rep); notify(rep)
    wk = f"{now.isocalendar().year}-{now.isocalendar().week}"
    if now.dayofweek == 6 and now.hour >= 18 and state.get("last_report") != wk:
        state["last_report"] = wk
        rep = weekly_report(load_journal())
        log(rep)
        notify(rep)
        if TG and TG.on and os.path.exists(JOURNAL):
            try:
                TG.send_file(JOURNAL, "Journal der Woche – einfach an Claude weiterleiten")
            except Exception as e:
                log(f"Journal senden fehlgeschlagen: {e}")
        if TREND["on"]:
            notify(trend_report(load_trend(), load_journal()))
            if TG and TG.on and os.path.exists(TREND_JOURNAL):
                try:
                    TG.send_file(TREND_JOURNAL, "Trendfolge-Journal der Woche – bitte auch an Claude weiterleiten")
                except Exception as e:
                    log(f"Trendfolge-Journal senden fehlgeschlagen: {e}")
    return state


def main():
    if "--selftest" in sys.argv:          # wird vor jedem Update mit der NEUEN Version ausgeführt
        df = fetch(CFG["live_symbols"][0])
        assert len(df) > 500, "zu wenige Kerzen"
        signal(df)
        for over in SHADOW_VARIANTS.values():
            signal(df, **over)
        summary(load_journal() if os.path.exists(JOURNAL) else [], quiet=True)
        weekly_report(load_journal() if os.path.exists(JOURNAL) else [])
        stats(load_journal() if os.path.exists(JOURNAL) else [])
        t4 = fetch(TREND["symbols"][0], 1000, "4h")
        assert len(t4) > 250, "zu wenige 4h-Kerzen"
        tr_rows = []
        trend_process(tr_rows, TREND["symbols"][0], t4, t4.index[0])
        assert tr_rows, "Trendfolge findet keine Signale"
        trend_line(tr_rows); trend_report(tr_rows, [])
        jr = load_journal() if os.path.exists(JOURNAL) else []
        guard_report(jr, tr_rows); simulation_report(jr, tr_rows)
        assert json.load(open(SCORE_FILE, encoding="utf-8"))["table"], "score_table.json leer"
        print("SELFTEST OK", VERSION)
        return
    if "--test" in sys.argv:
        for sym in CFG["live_symbols"] + CFG["shadow_symbols"]:
            df = fetch(sym)
            log(f"{sym}: {len(df)} Kerzen, letzte {df.index[-1]} Schluss {fmt(df.close.iloc[-1])}, Signal: {signal(df)}")
        return
    global TG
    TG = Telegram()
    if TG.on:
        TG.link_chat()
    else:
        log("Telegram nicht eingerichtet – Signale kommen als Popup am PC (siehe LIESMICH.md)")
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    AUTO["on"] = state.get("auto", CFG["auto_trade"])
    GUARD["on"] = state.get("schutz", GUARD["on"])
    STATE_REF.clear(); STATE_REF.update(state)
    log("LSR Paper-Bot läuft. Fenster offen lassen. Beenden mit Strg+C.")
    notify(f"▶️ Paper-Bot {VERSION} gestartet ({'🤖 handelt selbst auf Papier' if AUTO['on'] else '🙋 fragt dich'}). Live: " + ", ".join(CFG["live_symbols"]) +
           (" · Schattenmodus: " + ", ".join(CFG["shadow_symbols"]) + " + knappe BTC-Signale" if CFG["shadow"] else "") +
           (f" · Trendfolge-Test: {len(TREND['symbols'])} Coins" if TREND["on"] else ""))
    summary(load_journal())
    while True:
        try:
            state = step(state)
            if TREND["on"]:
                try:                       # ein Fehler hier darf die BTC-Strategie nie stören
                    trend_step(state)
                except Exception as e:
                    log(f"Trendfolge-Fehler: {e}")
            guard_notify(state)
            if state.get("errors", 0) >= 3:
                notify("✅ Läuft wieder normal.")
            state["errors"] = 0
            state = maybe_weekly(state)
            state["auto"] = AUTO["on"]
            state["schutz"] = GUARD["on"]
            json.dump(state, open(STATE, "w"))
        except KeyboardInterrupt:
            raise
        except Exception as e:
            log(f"Fehler: {e} – neuer Versuch in 60 s")
            state["errors"] = state.get("errors", 0) + 1
            if state["errors"] == 3:
                notify(f"⚠️ Der Bot hat gerade wiederholt Fehler: {str(e)[:200]}\nIch versuche es weiter. "
                       "Leite diese Nachricht an Claude weiter, falls sie öfter kommt.")
            time.sleep(60); continue
        wake = time.time() + (300 - time.time() % 300 + 3)   # kurz nach jedem 5-Minuten-Schluss
        while time.time() < wake:
            if TG and TG.on:
                try:
                    for u in TG.updates(wait=int(min(25, max(1, wake - time.time())))):
                        TG.handle(u)
                except Exception:
                    time.sleep(5)
            else:
                time.sleep(max(0, wake - time.time()))
        if int(time.time() // 3600) % 6 == 0 and int(time.time() % 3600) < 300:
            summary(load_journal())


if __name__ == "__main__":
    main()
