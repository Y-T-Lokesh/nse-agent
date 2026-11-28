import os
import sys
import asyncio
import datetime
from zoneinfo import ZoneInfo
from telegram import Bot
from telegram.constants import ParseMode

from nse_telegram_bot import scanner, sentinel, intel_engine, desk

IST = ZoneInfo("Asia/Kolkata")

async def run_task(mode: str):
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = int(os.environ["TELEGRAM_CHAT_ID"])
    bot = Bot(token=token)
    now_ist = datetime.datetime.now(IST)

    if mode == "auto":
        if 8 <= now_ist.hour < 9:
            mode = "premarket"
        elif 9 <= now_ist.hour < 10:
            mode = "morning_pulse"
        elif now_ist.weekday() == 4 and now_ist.hour >= 16:
            mode = "weekly_audit"
        else:
            mode = "sentinel"

    if mode == "premarket":
        fii = desk.get_fii_dii_summary()
        sent = intel_engine.get_broad_market_sentiment_brief()
        await bot.send_message(chat_id=chat_id, text=f"🌅 *8:45 AM IST Pre-Market Briefing*\n\n{fii}\n\n{sent}")

    elif mode == "morning_pulse":
        report = scanner.generate_pulse_report(90, "9:30 AM IST Intraday Confidence Scan")
        await bot.send_message(chat_id=chat_id, text=report)

    elif mode == "weekly_audit":
        audit = desk.generate_journal_audit()
        await bot.send_message(chat_id=chat_id, text=f"📆 *Weekly Friday Performance Audit*\n\n{audit}")

    elif mode == "sentinel":
        alerts = sentinel.check_feeds_sync()
        for title, alert, link in alerts:
            icon = "🟢 BULLISH" if alert.impact_direction == "POSITIVE" else "🔴 BEARISH"
            msg = (
                f"🚨 *BREAKING NSE CATALYST*\n"
                f"*{alert.nse_ticker}* — {icon} (Impact: {alert.severity_score}/10)\n\n"
                f"📰 *Headline:* {title}\n"
                f"💡 *Gemini Analysis:* {alert.trader_summary}\n"
                f"🔗 [Read Article]({link})"
            )
            await bot.send_message(chat_id=chat_id, text=msg, parse_mode=ParseMode.MARKDOWN, disable_web_page_preview=True)

        for target_chat, alert_msg in desk.check_triggered_alerts():
            await bot.send_message(chat_id=target_chat, text=alert_msg, parse_mode=ParseMode.MARKDOWN)

if __name__ == "__main__":
    selected_mode = sys.argv[1] if len(sys.argv) > 1 else "auto"
    asyncio.run(run_task(selected_mode))
