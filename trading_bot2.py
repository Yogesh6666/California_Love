import os
import datetime
import sqlite3
import logging
import requests
import pandas as pd
import numpy as np
import yfinance as yf
import joblib
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass

# ==========================================
# 0. LOGGING & ENVIRONMENT SETUP
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("trading_report.txt"), logging.StreamHandler()]
)

ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "").strip()
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "").strip()
MEGABULL_API_KEY = os.getenv("MEGABULL_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

DB_FILE = "bot_memory.db"
MODEL_FILE = "model.joblib"
DEFAULT_CAPITAL = 100000.0
ML_CONFIDENCE_THRESHOLD = 0.54
MAX_OPEN_POSITIONS = 25

# Global Multi-Asset Universe
ASSET_UNIVERSE = {
    # --- Indian Equities (NSE) ---
    "SBIN.NS": "INDIAN_EQUITY",
    "HDFCBANK.NS": "INDIAN_EQUITY",
    "RELIANCE.NS": "INDIAN_EQUITY",
    "INFY.NS": "INDIAN_EQUITY",
    "TCS.NS": "INDIAN_EQUITY",
    "ICICIBANK.NS": "INDIAN_EQUITY",

    # --- US Equities & ETFs ---
    "AAPL": "US_EQUITY",
    "NVDA": "US_EQUITY",
    "MSFT": "US_EQUITY",
    "TSLA": "US_EQUITY",
    "SPY": "US_EQUITY",
    "QQQ": "US_EQUITY",

    # --- Crypto (24/7) ---
    "BTC-USD": "CRYPTO",
    "ETH-USD": "CRYPTO",
    "SOL-USD": "CRYPTO",
    "XRP-USD": "CRYPTO",
    "BNB-USD": "CRYPTO",

    # --- Forex Majors ---
    "EURUSD=X": "FOREX",
    "GBPUSD=X": "FOREX",
    "USDJPY=X": "FOREX",
    "AUDUSD=X": "FOREX",
    "USDCAD=X": "FOREX",
    "USDCHF=X": "FOREX",
    "NZDUSD=X": "FOREX",

    # --- Forex Minors & INR ---
    "EURGBP=X": "FOREX",
    "EURJPY=X": "FOREX",
    "GBPJPY=X": "FOREX",
    "AUDJPY=X": "FOREX",
    "USDINR=X": "FOREX",

    # --- Global Indices ---
    "^NSEI": "INDEX",
    "^NSEBANK": "INDEX",
    "^GSPC": "INDEX",
    "^IXIC": "INDEX",
    "^DJI": "INDEX",
    "^FTSE": "INDEX",
    "^N225": "INDEX",

    # --- Precious Metals & Commodities ---
    "GC=F": "COMMODITY",   # Gold Futures
    "SI=F": "COMMODITY",   # Silver Futures
    "CL=F": "COMMODITY",   # Crude Oil WTI
    "BZ=F": "COMMODITY",   # Brent Crude Oil
    "NG=F": "COMMODITY",   # Natural Gas
    "HG=F": "COMMODITY",   # Copper
    "PL=F": "COMMODITY",   # Platinum
    "PA=F": "COMMODITY",   # Palladium
    "ZC=F": "COMMODITY",   # Corn
    "ZW=F": "COMMODITY",   # Wheat
}

# ==========================================
# 1. BROKER & TELEGRAM ADAPTERS
# ==========================================
trading_client = None
account_capital = DEFAULT_CAPITAL

if ALPACA_API_KEY and ALPACA_SECRET_KEY:
    try:
        trading_client = TradingClient(ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=True)
        account = trading_client.get_account()
        account_capital = float(account.buying_power)
        logging.info(f"[ALPACA] Connected. Paper Buying Power: ${account_capital:,.2f}")
    except Exception as e:
        logging.warning(f"[ALPACA] Connection warning: {e}")

class MegabullAdapter:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.megabull.in"
        self.headers = {"api-key": self.api_key, "Content-Type": "application/json"}
        self.instrument_cache = {}
        if self.api_key:
            self._load_instruments()

    def _load_instruments(self):
        try:
            res = requests.get(
                f"{self.base_url}/api/marketwatch/instruments",
                headers={"api-key": self.api_key},
                timeout=8
            )
            if res.status_code == 200:
                csv_url = res.json().get("downloadUrl")
                if csv_url:
                    df_inst = pd.read_csv(csv_url)
                    for _, row in df_inst.iterrows():
                        sym = str(row.get("tradingSymbol", "")).upper()
                        token = str(row.get("instrumentToken", ""))
                        if sym and token:
                            self.instrument_cache[sym] = token
                    logging.info(f"[MEGABULL] Loaded {len(self.instrument_cache)} tokens.")
        except Exception as e:
            logging.warning(f"[MEGABULL] Instrument load skipped: {e}")

    def place_order(self, symbol: str, qty: int, side: str, price: float) -> bool:
        if not self.api_key:
            return False
        clean_sym = symbol.replace(".NS", "").upper()
        token = self.instrument_cache.get(clean_sym)
        if not token:
            return False
        payload = {
            "instrumentToken": token,
            "qty": max(1, int(qty)),
            "type": side.upper(),
            "duration": "MIS",
            "orderType": "LIMIT",
            "price": round(float(price), 2)
        }
        try:
            res = requests.post(
                f"{self.base_url}/api/order/buysell",
                headers=self.headers,
                json=payload,
                timeout=8
            )
            return res.status_code in (200, 201)
        except Exception:
            return False

megabull = MegabullAdapter(MEGABULL_API_KEY)

def send_telegram(text: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logging.info("[TELEGRAM] Not configured; skipping push.")
        return
    try:
        # Telegram max message length is 4096 chars
        for i in range(0, len(text), 4000):
            requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
                json={"chat_id": TELEGRAM_CHAT_ID, "text": text[i:i+4000], "parse_mode": "Markdown"},
                timeout=10
            )
    except Exception as e:
        logging.warning(f"[TELEGRAM] Push error: {e}")

def get_nse_top_gainers():
    try:
        headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
        res = requests.get(
            "https://www.nseindia.com/api/live-analysis-variations?index=gainers",
            headers=headers,
            timeout=6
        )
        if res.status_code == 200:
            return [f"{x['symbol']}.NS" for x in res.json().get("NIFTY", {}).get("data", [])[:5]]
    except Exception:
        pass
    return []

# ==========================================
# 2. DATABASE & TRADE LIFECYCLE MANAGER
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        ticker TEXT,
        sector TEXT,
        action TEXT,
        entry_price REAL,
        qty REAL,
        stop_loss REAL,
        take_profit REAL,
        exit_price REAL,
        pnl REAL DEFAULT 0.0,
        status TEXT
    )
    """)
    conn.commit()
    conn.close()

def evaluate_open_trades(latest_prices: dict):
    """Checks all OPEN trades against latest prices and closes TP/SL hits."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("SELECT id, ticker, action, entry_price, qty, stop_loss, take_profit FROM trades WHERE status = 'OPEN'")
    rows = cur.fetchall()
    closed_events = []

    for tid, ticker, action, entry, qty, sl, tp in rows:
        price = latest_prices.get(ticker)
        if price is None:
            continue
        hit = None
        if action == "BUY":
            if price >= tp:
                hit = "TP_HIT"
            elif price <= sl:
                hit = "SL_HIT"
        if hit:
            pnl = round((price - entry) * qty, 2)
            cur.execute(
                "UPDATE trades SET exit_price = ?, pnl = ?, status = ? WHERE id = ?",
                (round(price, 4), pnl, hit, tid)
            )
            closed_events.append(f"{hit}: {ticker} | PnL: {pnl:+.2f}")

    conn.commit()
    conn.close()
    return closed_events

# ==========================================
# 3. TECHNICAL FEATURES & SELF-LEARNING ML
# ==========================================
FEATURE_COLS = ["RSI", "ATR_Pct", "BB_Width", "EMA_Ratio", "Momentum_5", "Vol_Ratio"]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"].replace(0, np.nan).fillna(1.0)

    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["RSI"] = 100 - (100 / (1 + (gain / (loss + 1e-9))))

    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    df["ATR_Pct"] = df["ATR"] / (close + 1e-9)

    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["BB_Width"] = (2 * std20) / (ma20 + 1e-9)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["EMA_Ratio"] = (ema12 / (ema26 + 1e-9)) - 1.0

    df["Momentum_5"] = close.pct_change(5)
    df["Vol_Ratio"] = vol / (vol.rolling(20).mean() + 1e-9)
    df["Target"] = (close.shift(-1) > close).astype(int)
    return df

def load_or_train_model(training_frames: list):
    if not training_frames:
        if os.path.exists(MODEL_FILE):
            return joblib.load(MODEL_FILE)
        return None

    full_df = pd.concat(training_frames, ignore_index=True).dropna(subset=FEATURE_COLS + ["Target"])
    if len(full_df) < 120:
        if os.path.exists(MODEL_FILE):
            return joblib.load(MODEL_FILE)
        return None

    X = full_df[FEATURE_COLS]
    y = full_df["Target"]

    model = XGBClassifier(
        n_estimators=80,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )
    tscv = TimeSeriesSplit(n_splits=3)
    for train_idx, _ in tscv.split(X):
        model.fit(X.iloc[train_idx], y.iloc[train_idx])

    model.fit(X, y)
    joblib.dump(model, MODEL_FILE)
    logging.info(f"[ML] Model retrained on {len(full_df)} global bars and saved to {MODEL_FILE}.")
    return model

# ==========================================
# 4. MAIN TRADING ENGINE CYCLE
# ==========================================
def run_engine():
    init_db()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    now_ist = now_utc + datetime.timedelta(hours=5, minutes=30)
    stamp = now_ist.strftime("%Y-%m-%d %H:%M IST")

    # Add dynamic NSE gainers to scan list
    universe = dict(ASSET_UNIVERSE)
    for sym in get_nse_top_gainers():
        universe[sym] = "INDIAN_EQUITY"

    logging.info(f"=== GLOBAL QUANT SCAN STARTED ({stamp}) | {len(universe)} Assets ===")

    market_data = {}
    latest_prices = {}
    training_frames = []

    for ticker, sector in universe.items():
        try:
            df = yf.download(ticker, period="6mo", interval="1d", progress=False)
            if df is None or len(df) < 60:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = add_features(df)
            market_data[ticker] = (sector, df)
            latest_prices[ticker] = float(df["Close"].iloc[-1])
            training_frames.append(df[FEATURE_COLS + ["Target"]].dropna())
        except Exception as e:
            logging.warning(f"[DATA SKIP] {ticker}: {e}")

    # Step A: Evaluate & close existing open trades
    closed_events = evaluate_open_trades(latest_prices)

    # Step B: Retrain / load global self-learning model
    model = load_or_train_model(training_frames)

    # Step C: Scan all assets and enter high-confidence setups
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*), COALESCE(SUM(pnl), 0.0) FROM trades WHERE status != 'OPEN'")
    total_closed, total_pnl = cur.fetchone()
    cur.execute("SELECT ticker FROM trades WHERE status = 'OPEN'")
    open_tickers = {r[0] for r in cur.fetchall()}

    new_entries = []
    if model is not None:
        for ticker, (sector, df) in market_data.items():
            if ticker in open_tickers or len(open_tickers) >= MAX_OPEN_POSITIONS:
                continue
            latest = df.iloc[-1]
            if latest[FEATURE_COLS].isna().any():
                continue

            feat_df = pd.DataFrame([latest[FEATURE_COLS].values], columns=FEATURE_COLS)
            prob = float(model.predict_proba(feat_df)[0][1])

            if prob >= ML_CONFIDENCE_THRESHOLD:
                price = float(latest["Close"])
                atr = float(latest["ATR"]) if not pd.isna(latest["ATR"]) and latest["ATR"] > 0 else price * 0.015
                sl = round(price - (1.5 * atr), 4)
                tp = round(price + (2.5 * atr), 4)
                risk_capital = account_capital * 0.02
                qty = round(max(risk_capital / price, 0.001), 4)

                route = "PAPER_LEDGER"
                if sector == "INDIAN_EQUITY" and megabull.place_order(ticker, max(1, int(qty)), "BUY", price):
                    route = "MEGABULL"
                elif sector == "US_EQUITY" and trading_client:
                    try:
                        req = MarketOrderRequest(
                            symbol=ticker,
                            qty=round(qty, 2),
                            side=OrderSide.BUY,
                            time_in_force=TimeInForce.DAY,
                            order_class=OrderClass.BRACKET,
                            take_profit=TakeProfitRequest(limit_price=round(tp, 2)),
                            stop_loss=StopLossRequest(stop_price=round(sl, 2))
                        )
                        trading_client.submit_order(req)
                        route = "ALPACA"
                    except Exception:
                        pass
                elif sector == "CRYPTO" and trading_client:
                    try:
                        req = MarketOrderRequest(
                            symbol=ticker.replace("-", "/"),
                            qty=qty,
                            side=OrderSide.BUY,
                            time_in_force=TimeInForce.GTC
                        )
                        trading_client.submit_order(req)
                        route = "ALPACA_CRYPTO"
                    except Exception:
                        pass

                cur.execute(
                    """INSERT INTO trades (timestamp, ticker, sector, action, entry_price, qty, stop_loss, take_profit, status)
                    VALUES (?, ?, ?, 'BUY', ?, ?, ?, ?, 'OPEN')""",
                    (stamp, ticker, sector, round(price, 4), qty, sl, tp)
                )
                conn.commit()
                open_tickers.add(ticker)
                new_entries.append(f"• *{ticker}* ({sector}) | {route} | Prob `{prob:.2f}` | Entry `{price:.2f}` | TP `{tp:.2f}` | SL `{sl:.2f}`")

    conn.close()

    # Step D: Build & Send Report
    report = [
        f"🤖 *GLOBAL QUANT ENGINE REPORT*",
        f"🕒 {stamp}",
        f"🌐 Assets Scanned: `{len(market_data)}` | Open: `{len(open_tickers)}`",
        f"💰 Closed Trades: `{total_closed}` | Cumulative PnL: `{total_pnl:+.2f}`",
        ""
    ]
    if closed_events:
        report.append("✅ *Closed This Cycle:*")
        report.extend([f"• {c}" for c in closed_events])
        report.append("")
    if new_entries:
        report.append("🚀 *New Signals Entered:*")
        report.extend(new_entries)
    else:
        report.append("ℹ️ *No new high-confidence entries this cycle.*")

    full_text = "\n".join(report)
    with open("trading_report.txt", "a") as f:
        f.write(f"\n{full_text}\n")
    send_telegram(full_text)
    logging.info("=== CYCLE COMPLETE ===")

if __name__ == "__main__":
    run_engine()
