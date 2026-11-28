import os
import asyncio
import logging
import datetime
from zoneinfo import ZoneInfo
import feedparser
import pandas as pd
import yfinance as yf
from typing import Literal, List, Set
from pydantic import BaseModel, Field
from google.genai import types
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import Application, CommandHandler, ContextTypes

from llm_client import generate_with_fallback
from market_intel import NSEIntelligenceEngine
from trading_desk import TradingDeskTools

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
SUBSCRIBERS_FILE = "subscribers.txt"

def load_subscribers() -> Set[int]:
    chats = set()
    env_chat = os.environ.get("TELEGRAM_CHAT_ID")
    if env_chat and env_chat.strip().isdigit():
        chats.add(int(env_chat.strip()))
    if os.path.exists(SUBSCRIBERS_FILE):
        with open(SUBSCRIBERS_FILE, "r") as f:
            for line in f:
                if line.strip().isdigit():
                    chats.add(int(line.strip()))
    return chats

def save_subscriber(chat_id: int):
    if chat_id not in SUBSCRIBED_CHATS:
        SUBSCRIBED_CHATS.add(chat_id)
        with open(SUBSCRIBERS_FILE, "a") as f:
            f.write(f"{chat_id}\n")

SUBSCRIBED_CHATS: Set[int] = load_subscribers()

FALLBACK_LARGE_CAP = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "BHARTIARTL.NS", "SBIN.NS", "LT.NS", "ITC.NS", "TMPV.NS", "TMCV.NS",
    "SUNPHARMA.NS", "NTPC.NS", "M&M.NS", "BAJFINANCE.NS", "HAL.NS", "BEL.NS",
    "TATASTEEL.NS", "HINDALCO.NS", "JSWSTEEL.NS", "COALINDIA.NS", "POWERGRID.NS"
]

FALLBACK_MID_CAP = [
    "PERSISTENT.NS", "COFORGE.NS", "DIXON.NS", "TRENT.NS", "POLYCAB.NS",
    "FEDERALBNK.NS", "IDFCFIRSTB.NS", "CUMMINSIND.NS", "ASTRAL.NS",
    "SUZLON.NS", "KPITTECH.NS", "BSE.NS", "VOLTAS.NS", "MAXHEALTH.NS",
    "BANKBARODA.NS", "CANBK.NS", "PNB.NS", "TATAPOWER.NS", "IREDA.NS"
]

def fetch_nse_index_symbols(url: str, fallback: List[str]) -> List[str]:
    try:
        df = pd.read_csv(url, storage_options={"User-Agent": "Mozilla/5.0"})
        symbols = []
        for s in df["Symbol"].dropna().tolist():
            sym = str(s).strip()
            if "NIFTY" in sym or sym == "TATAMOTORS":
                continue
            symbols.append(f"{sym}.NS")
        if "TATAMOTORS" in df["Symbol"].values:
            symbols.extend(["TMPV.NS", "TMCV.NS"])
        return symbols if len(symbols) > 20 else fallback
    except Exception as e:
        logger.warning(f"Could not fetch NSE CSV ({e}), using fallback watchlist.")
        return fallback

LARGE_CAP_NSE = fetch_nse_index_symbols(
    "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv",
    fallback=FALLBACK_LARGE_CAP
)
MID_CAP_NSE = fetch_nse_index_symbols(
    "https://nsearchives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
    fallback=FALLBACK_MID_CAP
)

COMPANY_KEYWORD_MAP = {
    "RELIANCE": "RELIANCE.NS", "TCS": "TCS.NS", "TATA CONSULTANCY": "TCS.NS",
    "HDFC BANK": "HDFCBANK.NS", "ICICI BANK": "ICICIBANK.NS", "INFOSYS": "INFY.NS",
    "AIRTEL": "BHARTIARTL.NS", "SBI": "SBIN.NS", "STATE BANK": "SBIN.NS",
    "LARSEN": "LT.NS", "TATA MOTORS": "TMPV.NS", "HAL": "HAL.NS",
    "HINDUSTAN AERONAUTICS": "HAL.NS", "BHARAT ELECTRONICS": "BEL.NS",
    "DIXON": "DIXON.NS", "PERSISTENT": "PERSISTENT.NS", "COFORGE": "COFORGE.NS",
    "POLYCAB": "POLYCAB.NS", "SUZLON": "SUZLON.NS", "KPIT": "KPITTECH.NS",
    "BAJAJ FINANCE": "BAJFINANCE.NS", "MAHINDRA": "M&M.NS", "TRENT": "TRENT.NS",
    "TATA STEEL": "TATASTEEL.NS", "JSW STEEL": "JSWSTEEL.NS", "HINDALCO": "HINDALCO.NS",
    "TATA POWER": "TATAPOWER.NS", "NTPC": "NTPC.NS", "IREDA": "IREDA.NS",
    "ADANI": "ADANIENT.NS", "WIPRO": "WIPRO.NS", "HCL TECH": "HCLTECH.NS",
    "AXIS BANK": "AXISBANK.NS", "KOTAK": "KOTAKBANK.NS", "MARUTI": "MARUTI.NS"
}

class NSEMarketScanner:
    def get_market_pulse(self) -> dict:
        indices = {
            "Nifty 50": "^NSEI",
            "Bank Nifty": "^NSEBANK",
            "Nifty Midcap 50": "^NSEMDCP50",
            "India VIX": "^INDIAVIX"
        }
        pulse = {}
        data = yf.download(list(indices.values()), period="5d", interval="1d", progress=False, group_by="ticker")
        for name, symbol in indices.items():
            try:
                df = data[symbol].dropna()
                if df.empty or len(df) < 2:
                    continue
                curr = float(df["Close"].iloc[-1])
                prev = float(df["Close"].iloc[-2])
                chg = ((curr - prev) / prev) * 100
                pulse[name] = {"level": round(curr, 2), "change_pct": round(chg, 2)}
            except Exception:
                pulse[name] = {"level": 0.0, "change_pct": 0.0}
        return pulse

    def score_intraday_batch(self, tickers: List[str]) -> List[dict]:
        """Pure Multi-Timeframe Candlestick Scorer (3-mo Daily + 5-day 15-min Candles)."""
        daily_data = yf.download(tickers, period="3mo", interval="1d", progress=False, group_by="ticker", threads=True)
        intra_data = yf.download(tickers, period="5d", interval="15m", progress=False, group_by="ticker", threads=True)
        scored_stocks = []

        for ticker in tickers:
            try:
                if ticker not in daily_data or ticker not in intra_data:
                    continue
                d_df = daily_data[ticker].dropna()
                i_df = intra_data[ticker].dropna()
                if d_df.empty or len(d_df) < 50 or i_df.empty or len(i_df) < 30:
                    continue

                d_close = d_df["Close"]
                d_ema20 = float(d_close.ewm(span=20, adjust=False).mean().iloc[-1])
                d_sma50 = float(d_close.rolling(50).mean().iloc[-1])
                high_20d = float(d_df["High"].iloc[-21:-1].max())
                low_20d = float(d_df["Low"].iloc[-21:-1].min())

                i_df["Date"] = i_df.index.date
                unique_dates = sorted(i_df["Date"].unique())
                if len(unique_dates) < 2:
                    continue

                today_df = i_df[i_df["Date"] == unique_dates[-1]].copy()
                prev_day_df = i_df[i_df["Date"] == unique_dates[-2]]

                prev_close = float(prev_day_df["Close"].iloc[-1])
                prev_high = float(prev_day_df["High"].max())
                prev_low = float(prev_day_df["Low"].min())

                today_open = float(today_df["Open"].iloc[0])
                curr_price = float(today_df["Close"].iloc[-1])
                pct_change = ((curr_price - prev_close) / prev_close) * 100
                move_from_open = ((curr_price - today_open) / today_open) * 100

                tp = (today_df["High"] + today_df["Low"] + today_df["Close"]) / 3
                cum_vol = today_df["Volume"].cumsum()
                vwap = float((tp * today_df["Volume"]).cumsum().iloc[-1] / cum_vol.iloc[-1]) if cum_vol.iloc[-1] > 0 else curr_price

                first_bar_vol = float(today_df["Volume"].iloc[0])
                avg_bar_vol = float(i_df["Volume"].mean())
                open_rvol = first_bar_vol / avg_bar_vol if avg_bar_vol > 0 else 1.0
                ema20_15m = float(i_df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])

                # Rising Confidence (0 - 100)
                rising = 0
                if curr_price > d_ema20 > d_sma50:
                    rising += 20
                elif curr_price > d_ema20:
                    rising += 10
                if curr_price > high_20d:
                    rising += 15
                if today_open > prev_high and curr_price >= today_open:
                    rising += 25
                elif curr_price > prev_high and move_from_open > 0.4:
                    rising += 20
                if open_rvol >= 1.8 and pct_change > 0:
                    rising += min(20, int(open_rvol * 8))
                if curr_price > vwap and curr_price > ema20_15m:
                    rising += 20
                elif curr_price > vwap:
                    rising += 10

                # Falling Confidence (0 - 100)
                falling = 0
                if curr_price < d_ema20 < d_sma50:
                    falling += 20
                elif curr_price < d_ema20:
                    falling += 10
                if curr_price < low_20d:
                    falling += 15
                if today_open < prev_low and curr_price <= today_open:
                    falling += 25
                elif curr_price < prev_low and move_from_open < -0.4:
                    falling += 20
                if open_rvol >= 1.8 and pct_change < 0:
                    falling += min(20, int(open_rvol * 8))
                if curr_price < vwap and curr_price < ema20_15m:
                    falling += 20
                elif curr_price < vwap:
                    falling += 10

                scored_stocks.append({
                    "ticker": ticker.replace(".NS", ""),
                    "price": round(curr_price, 2),
                    "pct_change": round(pct_change, 2),
                    "vwap": round(vwap, 2),
                    "open_rvol": round(open_rvol, 2),
                    "rising_confidence": min(100, rising),
                    "falling_confidence": min(100, falling)
                })
            except Exception:
                continue

        return scored_stocks

    def generate_pulse_report(self, min_score: int = 90, title_prefix: str = "Intraday Market Pulse") -> str:
        pulse = self.get_market_pulse()
        large_scores = self.score_intraday_batch(LARGE_CAP_NSE)
        mid_scores = self.score_intraday_batch(MID_CAP_NSE)

        top_large = [s for s in large_scores if s["rising_confidence"] >= min_score or s["falling_confidence"] >= min_score]
        top_mid = [s for s in mid_scores if s["rising_confidence"] >= min_score or s["falling_confidence"] >= min_score]

        prompt = f"""
        You are an Indian Equity Day-Trading Assistant formatting a Telegram message ({title_prefix}).
        Use clean bullet points and emojis (do NOT use Markdown tables).

        1. Broad Market Pulse: {pulse}
        2. Large Caps with Candlestick Confidence >= {min_score}%: {top_large}
        3. Mid Caps with Candlestick Confidence >= {min_score}%: {top_mid}

        Fallback Top 3 Closest Setups (show ONLY if no stocks hit >= {min_score}):
        Large Caps: {sorted(large_scores, key=lambda x: max(x['rising_confidence'], x['falling_confidence']), reverse=True)[:3]}
        Mid Caps: {sorted(mid_scores, key=lambda x: max(x['rising_confidence'], x['falling_confidence']), reverse=True)[:3]}

        Format:
        - Broad Market Regime (Nifty 50, Bank Nifty, Midcap 50, India VIX)
        - High-Confidence Setups (>={min_score} rating) separated into Rising and Falling, showing Price, % Change, VWAP, Opening RVOL, and Confidence Score.
        """
        return generate_with_fallback(prompt).text

class CatalystAlert(BaseModel):
    company_name: str
    nse_ticker: str
    is_major_catalyst: bool
    impact_direction: Literal["POSITIVE", "NEGATIVE", "NEUTRAL"]
    severity_score: int = Field(description="1 to 10 scale where 8+ is a major stock mover")
    trader_summary: str

class IndianNewsSentinel:
    def __init__(self):
        self.seen_links: Set[str] = set()
        self.rss_feeds = [
            "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
            "https://www.moneycontrol.com/rss/MCtopnews.xml",
            "https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml"
        ]

    def check_feeds_sync(self) -> List[tuple[str, CatalystAlert, str]]:
        triggered_alerts = []
        for feed_url in self.rss_feeds:
            try:
                feed = feedparser.parse(feed_url)
                for entry in feed.entries[:15]:
                    link = entry.get("link", entry.get("id", ""))
                    if not link or link in self.seen_links:
                        continue
                    self.seen_links.add(link)

                    title = entry.get("title", "")
                    summary = entry.get("summary", "")
                    full_text_upper = f"{title} {summary}".upper()

                    for keyword, ticker in COMPANY_KEYWORD_MAP.items():
                        if keyword in full_text_upper:
                            prompt = f"""
                            Analyze this breaking Indian stock market news for {ticker}:
                            Headline: {title}
                            Details: {summary}
                            Determine if this is a major positive or negative price catalyst on NSE/BSE.
                            """
                            res = generate_with_fallback(
                                prompt=prompt,
                                config=types.GenerateContentConfig(
                                    response_mime_type="application/json",
                                    response_schema=CatalystAlert,
                                    temperature=0.1,
                                ),
                            )
                            alert = CatalystAlert.model_validate_json(res.text)
                            if alert.is_major_catalyst and alert.severity_score >= 7:
                                triggered_alerts.append((title, alert, link))
                            break
            except Exception as e:
                logger.warning(f"RSS error on {feed_url}: {e}")
        return triggered_alerts

scanner = NSEMarketScanner()
sentinel = IndianNewsSentinel()
intel_engine = NSEIntelligenceEngine()
desk = TradingDeskTools()

async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    save_subscriber(chat_id)
    await update.message.reply_text(
        f"✅ *NSE 24/7 Trading Desk Active* (Chat ID: `{chat_id}`)\n\n"
        f"📊 *Scanners & Intel:*\n"
        f"• `/pulse` — Multi-timeframe candlestick confidence (0–100, >=90 filter)\n"
        f"• `/sentiment` — Market mood & sector tailwinds\n"
        f"• `/intel <TICKER>` — Company news, results & Reg 30 management filings\n"
        f"• `/fiidii` — FII/DII cash flows | `/deals` — Bulk & block deals\n\n"
        f"📐 *Execution & Risk:*\n"
        f"• `/plan <TICKER> [RISK_INR]` — ATR Entry, Stop-Loss, Targets & Qty\n"
        f"• `/watch <TICKER> <PRICE>` — 60s live price alert\n"
        f"• `/log` | `/close` | `/audit` — SQLite trade journal & AI coach\n\n"
        f"⏰ *Auto Schedules (IST):* 8:45 AM FII/DII, 9:30 AM Morning Scan, Fri 4:00 PM Audit, + 60s News Sentinel.",
        parse_mode=ParseMode.MARKDOWN
    )

async def pulse_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    save_subscriber(update.effective_chat.id)
    min_score = int(context.args[0]) if (context.args and context.args[0].isdigit()) else 90
    msg = await update.message.reply_text(f"⏳ Scanning {len(LARGE_CAP_NSE) + len(MID_CAP_NSE)} NSE stocks (Confidence >= {min_score})...")
    try:
        report = await asyncio.to_thread(scanner.generate_pulse_report, min_score, "On-Demand Candlestick Scan")
        await msg.edit_text(report)
    except Exception as e:
        await msg.edit_text(f"❌ Error: {e}")

async def sentiment_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    save_subscriber(update.effective_chat.id)
    msg = await update.message.reply_text("⏳ Analyzing NSE market & sector sentiment...")
    try:
        report = await asyncio.to_thread(intel_engine.get_broad_market_sentiment_brief)
        await msg.edit_text(report)
    except Exception as e:
        await msg.edit_text(f"❌ Error: {e}")

async def intel_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    save_subscriber(update.effective_chat.id)
    if not context.args:
        await update.message.reply_text("Usage: `/intel HAL`", parse_mode=ParseMode.MARKDOWN)
        return
    ticker = context.args[0].upper()
    msg = await update.message.reply_text(f"🔍 Checking sentiment, sector, results & management filings for *{ticker}*...", parse_mode=ParseMode.MARKDOWN)
    try:
        report = await asyncio.to_thread(intel_engine.analyze_stock_intel, ticker)
        await msg.edit_text(report, parse_mode=ParseMode.MARKDOWN)
    except Exception as e:
        await msg.edit_text(f"❌ Error: {e}")

async def plan_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: `/plan HAL` or `/plan HAL 3000`", parse_mode=ParseMode.MARKDOWN)
        return
    risk = float(context.args[1]) if len(context.args) > 1 else 2000.0
    msg = await update.message.reply_text("⏳ Calculating ATR levels & position size...")
    res = await asyncio.to_thread(desk.generate_trade_plan, context.args[0], risk)
    await msg.edit_text(res, parse_mode=ParseMode.MARKDOWN)

async def watch_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    save_subscriber(update.effective_chat.id)
    if len(context.args) < 2:
        await update.message.reply_text("Usage: `/watch HAL 4850`", parse_mode=ParseMode.MARKDOWN)
        return
    res = await asyncio.to_thread(desk.add_price_alert, update.effective_chat.id, context.args[0], float(context.args[1]))
    await update.message.reply_text(res, parse_mode=ParseMode.MARKDOWN)

async def fiidii_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = await update.message.reply_text("⏳ Fetching FII/DII institutional flows...")
    res = await asyncio.to_thread(desk.get_fii_dii_summary)
    await msg.edit_text(res)

async def deals_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = await update.message.reply_text("⏳ Scanning NSE/BSE Bulk & Block deals...")
    res = await asyncio.to_thread(desk.get_bulk_block_deals)
    await msg.edit_text(res)

async def log_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if len(context.args) < 5:
        await update.message.reply_text("Usage: `/log HAL BUY 4820 4750 4960`", parse_mode=ParseMode.MARKDOWN)
        return
    t, side, entry, sl, tgt = context.args[0], context.args[1], float(context.args[2]), float(context.args[3]), float(context.args[4])
    await update.message.reply_text(desk.log_trade(t, side, entry, sl, tgt), parse_mode=ParseMode.MARKDOWN)

async def close_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if len(context.args) < 2:
        await update.message.reply_text("Usage: `/close HAL 4910`", parse_mode=ParseMode.MARKDOWN)
        return
    await update.message.reply_text(desk.close_trade(context.args[0], float(context.args[1])), parse_mode=ParseMode.MARKDOWN)

async def audit_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = await update.message.reply_text("⏳ Auditing your SQLite trade journal...")
    res = await asyncio.to_thread(desk.generate_journal_audit)
    await msg.edit_text(res)

async def background_60s_job(context: ContextTypes.DEFAULT_TYPE):
    if not SUBSCRIBED_CHATS:
        return
    alerts = await asyncio.to_thread(sentinel.check_feeds_sync)
    for title, alert, link in alerts:
        icon = "🟢 BULLISH" if alert.impact_direction == "POSITIVE" else "🔴 BEARISH"
        msg = (
            f"🚨 *BREAKING NSE CATALYST*\n"
            f"*{alert.nse_ticker}* — {icon} (Impact: {alert.severity_score}/10)\n\n"
            f"📰 *Headline:* {title}\n"
            f"💡 *Gemini Analysis:* {alert.trader_summary}\n"
            f"🔗 [Read Article]({link})"
        )
        for chat_id in list(SUBSCRIBED_CHATS):
            try:
                await context.bot.send_message(chat_id=chat_id, text=msg, parse_mode=ParseMode.MARKDOWN, disable_web_page_preview=True)
            except Exception as e:
                logger.error(f"Alert send error: {e}")

    price_hits = await asyncio.to_thread(desk.check_triggered_alerts)
    for chat_id, alert_msg in price_hits:
        try:
            await context.bot.send_message(chat_id=chat_id, text=alert_msg, parse_mode=ParseMode.MARKDOWN)
        except Exception as e:
            logger.error(f"Price alert send error: {e}")

async def premarket_845_job(context: ContextTypes.DEFAULT_TYPE):
    if not SUBSCRIBED_CHATS:
        return
    fii = await asyncio.to_thread(desk.get_fii_dii_summary)
    sent = await asyncio.to_thread(intel_engine.get_broad_market_sentiment_brief)
    msg = f"🌅 *8:45 AM IST Pre-Market Institutional Briefing*\n\n{fii}\n\n{sent}"
    for chat_id in list(SUBSCRIBED_CHATS):
        await context.bot.send_message(chat_id=chat_id, text=msg)

async def morning_930_job(context: ContextTypes.DEFAULT_TYPE):
    if not SUBSCRIBED_CHATS:
        return
    report = await asyncio.to_thread(scanner.generate_pulse_report, 90, "9:30 AM IST Intraday Confidence Scan")
    for chat_id in list(SUBSCRIBED_CHATS):
        await context.bot.send_message(chat_id=chat_id, text=report)

async def friday_audit_job(context: ContextTypes.DEFAULT_TYPE):
    if not SUBSCRIBED_CHATS:
        return
    audit = await asyncio.to_thread(desk.generate_journal_audit)
    for chat_id in list(SUBSCRIBED_CHATS):
        await context.bot.send_message(chat_id=chat_id, text=f"📆 *Weekly Friday Performance Audit*\n\n{audit}")

def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise ValueError("Please set TELEGRAM_BOT_TOKEN in .env")

    app = Application.builder().token(token).build()

    for cmd, fn in [
        ("start", start_cmd), ("pulse", pulse_cmd), ("sentiment", sentiment_cmd),
        ("intel", intel_cmd), ("plan", plan_cmd), ("watch", watch_cmd),
        ("fiidii", fiidii_cmd), ("deals", deals_cmd), ("log", log_cmd),
        ("close", close_cmd), ("audit", audit_cmd),
    ]:
        app.add_handler(CommandHandler(cmd, fn))

    app.job_queue.run_repeating(background_60s_job, interval=60, first=10)
    app.job_queue.run_daily(premarket_845_job, time=datetime.time(8, 45, tzinfo=IST), days=(0, 1, 2, 3, 4))
    app.job_queue.run_daily(morning_930_job, time=datetime.time(9, 30, tzinfo=IST), days=(0, 1, 2, 3, 4))
    app.job_queue.run_daily(friday_audit_job, time=datetime.time(16, 0, tzinfo=IST), days=(4,))

    logger.info(f"NSE 24/7 Trading Desk started! ({len(LARGE_CAP_NSE)} Large + {len(MID_CAP_NSE)} Mid Caps)")
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()
