import sqlite3
import datetime
import requests
import feedparser
import yfinance as yf
from typing import List, Tuple
from llm_client import generate_with_fallback

DB_PATH = "trading_desk.db"

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS price_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                ticker TEXT NOT NULL,
                target_price REAL NOT NULL,
                direction TEXT NOT NULL,
                triggered INTEGER DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS trade_journal (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                target_price REAL NOT NULL,
                exit_price REAL,
                pnl_pct REAL,
                status TEXT DEFAULT 'OPEN',
                opened_at TEXT NOT NULL,
                closed_at TEXT
            )
        """)

init_db()

class TradingDeskTools:
    def generate_trade_plan(self, ticker: str, risk_inr: float = 2000.0) -> str:
        clean = ticker.upper().replace(".NS", "").strip()
        df = yf.Ticker(f"{clean}.NS").history(period="2mo", interval="1d").dropna()
        if df.empty or len(df) < 20:
            return f"❌ Could not fetch enough candle data for `{clean}`."

        high, low, close = df["High"], df["Low"], df["Close"]
        prev_close = close.shift(1)
        tr = (high - low).combine((high - prev_close).abs(), max).combine((low - prev_close).abs(), max)
        atr14 = float(tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean().iloc[-1])

        curr_price = float(close.iloc[-1])
        prev_day_high = float(high.iloc[-2])
        prev_day_low = float(low.iloc[-2])
        ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])

        is_bullish = curr_price >= ema20
        stop_dist = round(1.5 * atr14, 2)

        if is_bullish:
            side = "BUY (Long)"
            entry = round(max(curr_price, prev_day_high) if curr_price < prev_day_high else curr_price, 2)
            sl = round(entry - stop_dist, 2)
            t1 = round(entry + (2.0 * stop_dist), 2)
            t2 = round(entry + (3.0 * stop_dist), 2)
        else:
            side = "SELL / SHORT"
            entry = round(min(curr_price, prev_day_low) if curr_price > prev_day_low else curr_price, 2)
            sl = round(entry + stop_dist, 2)
            t1 = round(entry - (2.0 * stop_dist), 2)
            t2 = round(entry - (3.0 * stop_dist), 2)

        qty = max(1, int(risk_inr // stop_dist)) if stop_dist > 0 else 1
        capital_needed = round(qty * entry, 2)

        return (
            f"📐 *Trade Execution Plan: {clean}*\n"
            f"• *Bias:* {side} (20-EMA: ₹{ema20:.2f})\n"
            f"• *CMP:* ₹{curr_price:.2f} | *14-Day ATR:* ₹{atr14:.2f}\n\n"
            f"🎯 *Levels:*\n"
            f"• *Entry Trigger:* ₹{entry:.2f}\n"
            f"• *Stop-Loss (1.5x ATR):* ₹{sl:.2f} (Risk/sh: ₹{stop_dist:.2f})\n"
            f"• *Target 1 (1:2 R:R):* ₹{t1:.2f}\n"
            f"• *Target 2 (1:3 R:R):* ₹{t2:.2f}\n\n"
            f"⚖️ *Position Sizing (Max Risk ₹{risk_inr:,.0f}):*\n"
            f"• *Recommended Qty:* `{qty} shares`\n"
            f"• *Capital Required:* ₹{capital_needed:,.2f}"
        )

    def get_fii_dii_summary(self) -> str:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json",
            "Referer": "https://www.nseindia.com/reports/fii-dii",
        }
        raw_text = ""
        try:
            session = requests.Session()
            session.get("https://www.nseindia.com", headers=headers, timeout=8)
            resp = session.get("https://www.nseindia.com/api/fiidiiTradeReact", headers=headers, timeout=8)
            if resp.status_code == 200:
                raw_text = f"Direct NSE FII/DII API Data: {resp.json()}"
        except Exception:
            pass

        if not raw_text:
            feed = feedparser.parse("https://news.google.com/rss/search?q=FII+DII+net+buy+sell+crore+NSE+when:2d&hl=en-IN&gl=IN&ceid=IN:en")
            headlines = [e.get("title", "") for e in feed.entries[:6]]
            raw_text = f"Latest FII/DII Headlines: {headlines}"

        prompt = f"""
        Summarize the latest Indian Institutional FII & DII Cash Market Activity for a trader in 4 crisp Telegram bullet points (no tables):
        {raw_text}
        Include net Buy/Sell figures in ₹ Crore and what this implies for today's Nifty/Bank Nifty bias.
        """
        return generate_with_fallback(prompt).text

    def get_bulk_block_deals(self) -> str:
        feed = feedparser.parse("https://news.google.com/rss/search?q=NSE+BSE+bulk+deal+OR+block+deal+crore+when:2d&hl=en-IN&gl=IN&ceid=IN:en")
        headlines = [e.get("title", "") for e in feed.entries[:10]]
        if not headlines:
            return "No major NSE/BSE bulk or block deal headlines found in the last 48 hours."

        prompt = f"""
        Extract the key institutional Bulk/Block deals from these Indian market headlines in crisp Telegram bullet points (no tables):
        {headlines}
        Highlight the Stock Name, Buyer/Seller fund if mentioned, and whether it is bullish accumulation or bearish exit.
        """
        return generate_with_fallback(prompt).text

    def add_price_alert(self, chat_id: int, ticker: str, target_price: float) -> str:
        clean = ticker.upper().replace(".NS", "").strip()
        df = yf.Ticker(f"{clean}.NS").history(period="1d", interval="5m")
        if df.empty:
            return f"❌ Invalid NSE ticker `{clean}`."
        curr = float(df["Close"].iloc[-1])
        direction = "ABOVE" if target_price >= curr else "BELOW"

        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO price_alerts (chat_id, ticker, target_price, direction) VALUES (?, ?, ?, ?)",
                (chat_id, clean, target_price, direction),
            )
        return f"🔔 Alert set for *{clean}*: Will ping you when price crosses *{direction} ₹{target_price:.2f}* (Current: ₹{curr:.2f})."

    def check_triggered_alerts(self) -> List[Tuple[int, str]]:
        with sqlite3.connect(DB_PATH) as conn:
            rows = conn.execute("SELECT id, chat_id, ticker, target_price, direction FROM price_alerts WHERE triggered = 0").fetchall()
        if not rows:
            return []

        unique_syms = list({f"{r[2]}.NS" for r in rows})
        data = yf.download(unique_syms, period="1d", interval="5m", progress=False, group_by="ticker", threads=True)
        notifications = []

        with sqlite3.connect(DB_PATH) as conn:
            for alert_id, chat_id, ticker, target, direction in rows:
                sym = f"{ticker}.NS"
                try:
                    df = data[sym].dropna() if len(unique_syms) > 1 else data.dropna()
                    if df.empty:
                        continue
                    curr = float(df["Close"].iloc[-1])
                    hit = (direction == "ABOVE" and curr >= target) or (direction == "BELOW" and curr <= target)
                    if hit:
                        conn.execute("UPDATE price_alerts SET triggered = 1 WHERE id = ?", (alert_id,))
                        notifications.append((
                            chat_id,
                            f"🎯 *PRICE ALERT HIT: {ticker}*\nCrossed {direction} ₹{target:.2f} → Live Price: *₹{curr:.2f}*"
                        ))
                except Exception:
                    continue
        return notifications

    def log_trade(self, ticker: str, side: str, entry: float, sl: float, tgt: float) -> str:
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO trade_journal (ticker, side, entry_price, stop_loss, target_price, opened_at) VALUES (?, ?, ?, ?, ?, ?)",
                (ticker.upper(), side.upper(), entry, sl, tgt, now),
            )
        return f"📒 Logged *{side.upper()} {ticker.upper()}* @ ₹{entry:.2f} (SL: ₹{sl:.2f} | TGT: ₹{tgt:.2f})"

    def close_trade(self, ticker: str, exit_price: float) -> str:
        clean = ticker.upper()
        with sqlite3.connect(DB_PATH) as conn:
            row = conn.execute(
                "SELECT id, side, entry_price FROM trade_journal WHERE ticker = ? AND status = 'OPEN' ORDER BY id DESC LIMIT 1",
                (clean,),
            ).fetchone()
            if not row:
                return f"❌ No open trade found for `{clean}`."
            trade_id, side, entry = row
            pnl_pct = ((exit_price - entry) / entry) * 100 if side == "BUY" else ((entry - exit_price) / entry) * 100
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            conn.execute(
                "UPDATE trade_journal SET exit_price = ?, pnl_pct = ?, status = 'CLOSED', closed_at = ? WHERE id = ?",
                (exit_price, round(pnl_pct, 2), now, trade_id),
            )
        emoji = "✅" if pnl_pct >= 0 else "🔻"
        return f"{emoji} Closed *{clean}* @ ₹{exit_price:.2f} | Net P&L: *{pnl_pct:+.2f}%*"

    def generate_journal_audit(self) -> str:
        with sqlite3.connect(DB_PATH) as conn:
            trades = conn.execute("SELECT ticker, side, entry_price, stop_loss, target_price, exit_price, pnl_pct, status, opened_at FROM trade_journal ORDER BY id DESC LIMIT 30").fetchall()
        if not trades:
            return "📒 Your trade journal is empty. Log a trade using `/log HAL BUY 4820 4750 4960`."

        prompt = f"""
        Audit these recent NSE trades from my personal SQLite journal and provide a concise Telegram coaching summary (no tables):
        {trades}
        Calculate Win Rate, Average P&L %, best/worst setups, and 2 actionable risk-management improvements.
        """
        return generate_with_fallback(prompt).text
