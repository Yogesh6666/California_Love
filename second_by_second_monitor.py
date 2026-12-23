import os
import time
import sqlite3
import logging
import threading
import datetime
from typing import Dict, List, Tuple

import requests
import yfinance as yf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

DB_FILE = "bot_memory.db"
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

TICK_INTERVAL_SEC = 1.0
SCAN_INTERVAL_SEC = 15.0        # Throttled universe scan (adjust with caution for rate limits)
RETRAIN_INTERVAL_SEC = 1800.0   # 30 min background ML refresh hook
HEARTBEAT_INTERVAL_SEC = 900.0  # 15 min summary ping

WATCHLIST = [
    "BTC-USD", "ETH-USD", "SOL-USD",
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDINR=X",
    "GC=F", "SI=F", "CL=F",
    "^NSEI", "^GSPC",
    "RELIANCE.NS", "HDFCBANK.NS", "AAPL", "NVDA",
]


class PriceCache:
    def __init__(self):
        self._lock = threading.Lock()
        self._prices: Dict[str, float] = {}
        self._updated_at: Dict[str, float] = {}

    def update(self, quotes: Dict[str, float]):
        now = time.monotonic()
        with self._lock:
            for sym, px in quotes.items():
                if px and px > 0:
                    self._prices[sym] = px
                    self._updated_at[sym] = now

    def snapshot(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._prices)


def send_telegram(text: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text[:4000]},
            timeout=5,
        )
    except Exception as exc:
        logging.warning("Telegram error: %s", exc)


def fetch_batch_prices(symbols: List[str]) -> Dict[str, float]:
    """Best-effort batched fetch; swap this for broker/WebSocket ticks in production."""
    prices: Dict[str, float] = {}
    try:
        data = yf.download(
            tickers=" ".join(symbols),
            period="1d",
            interval="1m",
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if data is None or data.empty:
            return prices
        for sym in symbols:
            try:
                series = data[sym]["Close"].dropna() if hasattr(data.columns, "levels") else data["Close"].dropna()
                if not series.empty:
                    prices[sym] = float(series.iloc[-1])
            except Exception:
                continue
    except Exception as exc:
        logging.warning("Batch quote fetch failed: %s", exc)
    return prices


def monitor_open_trades(conn: sqlite3.Connection, prices: Dict[str, float]) -> List[str]:
    cur = conn.cursor()
    cur.execute(
        "SELECT id, ticker, action, entry_price, qty, stop_loss, take_profit "
        "FROM trades WHERE status = 'OPEN'"
    )
    open_rows = cur.fetchall()
    events = []

    for trade_id, ticker, action, entry, qty, sl, tp in open_rows:
        px = prices.get(ticker)
        if px is None:
            continue

        exit_reason = None
        if action == "BUY":
            if tp is not None and px >= tp:
                exit_reason = "TP_HIT"
            elif sl is not None and px <= sl:
                exit_reason = "SL_HIT"
        elif action == "SELL":
            if tp is not None and px <= tp:
                exit_reason = "TP_HIT"
            elif sl is not None and px >= sl:
                exit_reason = "SL_HIT"

        if exit_reason:
            pnl = (px - entry) * qty if action == "BUY" else (entry - px) * qty
            cur.execute(
                "UPDATE trades SET exit_price = ?, pnl = ?, status = ? WHERE id = ?",
                (round(px, 4), round(pnl, 2), exit_reason, trade_id),
            )
            events.append(f"{exit_reason} {ticker} @ {px:.4f} (PnL {pnl:+.2f})")

    if events:
        conn.commit()
    return events


def scan_opportunities(prices: Dict[str, float], prev_prices: Dict[str, float]) -> List[Tuple[str, float]]:
    """Lightweight 1s-cadence impulse check; gate real entries with your ML model & risk caps."""
    signals = []
    for sym, px in prices.items():
        prev = prev_prices.get(sym)
        if not prev or prev <= 0:
            continue
        pct_move = (px - prev) / prev
        if abs(pct_move) >= 0.005:  # 0.5% impulse placeholder
            signals.append((sym, pct_move))
    return signals


def main():
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    cache = PriceCache()
    stop_event = threading.Event()

    last_scan = 0.0
    last_retrain = time.monotonic()
    last_heartbeat = time.monotonic()
    prev_snapshot: Dict[str, float] = {}

    def poller_loop():
        nonlocal last_scan
        while not stop_event.is_set():
            now = time.monotonic()
            if now - last_scan >= SCAN_INTERVAL_SEC:
                quotes = fetch_batch_prices(WATCHLIST)
                cache.update(quotes)
                last_scan = now
            time.sleep(0.5)

    poller = threading.Thread(target=poller_loop, daemon=True)
    poller.start()

    logging.info("Started 1-second trade monitor.")
    try:
        while True:
            loop_start = time.monotonic()
            prices = cache.snapshot()

            if prices:
                closed = monitor_open_trades(conn, prices)
                for msg in closed:
                    logging.info("EXIT: %s", msg)
                    send_telegram(f"Trade closed: {msg}")

                opportunities = scan_opportunities(prices, prev_snapshot)
                if opportunities:
                    logging.info("Impulse candidates: %s", opportunities)
                prev_snapshot = prices

            now = time.monotonic()
            if now - last_retrain >= RETRAIN_INTERVAL_SEC:
                # Call your ML retrain function here in a separate thread/job
                logging.info("Triggering background model refresh hook.")
                last_retrain = now

            if now - last_heartbeat >= HEARTBEAT_INTERVAL_SEC:
                stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                logging.info("Heartbeat %s | cached symbols: %d", stamp, len(prices))
                last_heartbeat = now

            elapsed = time.monotonic() - loop_start
            time.sleep(max(0.0, TICK_INTERVAL_SEC - elapsed))
    except KeyboardInterrupt:
        logging.info("Stopping monitor...")
    finally:
        stop_event.set()
        conn.close()


if __name__ == "__main__":
    main()
