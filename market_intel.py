import urllib.parse
import feedparser
import yfinance as yf
from typing import Literal, List
from pydantic import BaseModel, Field
from google.genai import types
from llm_client import generate_with_fallback

class CompanyIntelReport(BaseModel):
    ticker: str
    overall_sentiment: Literal["BULLISH", "BEARISH", "MIXED", "NEUTRAL"]
    sentiment_score: int = Field(description="0 (extremely bearish) to 100 (extremely bullish)")
    sector_domain_impact: str = Field(description="How current sector/industry trends affect this stock")
    company_news_summary: str = Field(description="Key recent news impacting the company")
    earnings_results_update: str = Field(description="Recent quarterly results, order wins, or guidance (or 'No recent results news')")
    management_governance_update: str = Field(description="CEO/CFO/Board changes, credit rating changes, or Reg 30 filings (or 'No recent management changes')")
    key_risk_or_catalyst: str = Field(description="Single biggest trigger a trader must watch today")

class NSEIntelligenceEngine:
    def get_market_and_sector_sentiment(self) -> dict:
        sectors = {
            "Nifty 50": "^NSEI",
            "Nifty Bank": "^NSEBANK",
            "Nifty IT": "^CNXIT",
            "Nifty Auto": "^CNXAUTO",
            "Nifty Pharma": "^CNXPHARMA",
            "Nifty Metal": "^CNXMETAL",
            "Nifty FMCG": "^CNXFMCG",
            "India VIX": "^INDIAVIX",
        }
        sector_moves = {}
        data = yf.download(list(sectors.values()), period="5d", interval="1d", progress=False, group_by="ticker")
        for name, sym in sectors.items():
            try:
                df = data[sym].dropna()
                if len(df) >= 2:
                    curr = float(df["Close"].iloc[-1])
                    prev = float(df["Close"].iloc[-2])
                    chg = ((curr - prev) / prev) * 100
                    sector_moves[name] = f"{chg:+.2f}%"
            except Exception:
                continue
        return sector_moves

    def fetch_company_and_domain_headlines(self, company_or_ticker: str, limit: int = 12) -> List[str]:
        query = urllib.parse.quote(f"{company_or_ticker} NSE share OR results OR management OR sector when:7d")
        rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
        feed = feedparser.parse(rss_url)
        return [f"[{e.get('published', '')}] {e.get('title', '')}" for e in feed.entries[:limit] if e.get("title")]

    def analyze_stock_intel(self, ticker: str) -> str:
        clean_ticker = ticker.upper().replace(".NS", "").strip()
        sector_pulse = self.get_market_and_sector_sentiment()
        headlines = self.fetch_company_and_domain_headlines(clean_ticker, limit=15)

        prompt = f"""
        You are an Indian Equity Research & Corporate Governance Analyst (NSE/BSE).
        Analyze {clean_ticker} using the live sector performance and recent headlines below:

        1. Live NSE Sector Performance: {sector_pulse}
        2. Recent News & Corporate Headlines for {clean_ticker}:
        {chr(10).join(headlines) if headlines else "No major headlines found in last 7 days."}

        Check specifically for:
        - Overall Market & Sector/Domain Sentiment
        - Company-specific news
        - Quarterly Financial Results / Guidance / Order wins
        - Management / Board changes (CEO, CFO, MD) or Credit Rating / SEBI Reg 30 actions.
        """
        res = generate_with_fallback(
            prompt=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CompanyIntelReport,
                temperature=0.1,
            ),
        )
        report = CompanyIntelReport.model_validate_json(res.text)
        icon = "🟢" if report.overall_sentiment == "BULLISH" else "🔴" if report.overall_sentiment == "BEARISH" else "🟡"
        return (
            f"🧠 *NSE Intelligence Report: {report.ticker}*\n"
            f"{icon} *Sentiment:* {report.overall_sentiment} ({report.sentiment_score}/100)\n\n"
            f"🏭 *Domain & Sector Impact:*\n{report.sector_domain_impact}\n\n"
            f"📰 *Company News:*\n{report.company_news_summary}\n\n"
            f"📊 *Results & Earnings:*\n{report.earnings_results_update}\n\n"
            f"👔 *Management & Reg 30 Filings:*\n{report.management_governance_update}\n\n"
            f"🎯 *Key Catalyst to Watch:*\n{report.key_risk_or_catalyst}"
        )

    def get_broad_market_sentiment_brief(self) -> str:
        sector_pulse = self.get_market_and_sector_sentiment()
        macro_headlines = self.fetch_company_and_domain_headlines("Nifty Sensex FII DII RBI Indian stock market", limit=12)
        prompt = f"""
        Summarize today's overall Indian Stock Market (NSE/BSE) Sentiment for a trader in Telegram bullet points (no tables):
        1. Sector Indices Move: {sector_pulse}
        2. Macro & Market Headlines: {macro_headlines}
        Highlight: Overall Market Mood, Strongest vs Weakest Sectors, and major macro/policy drivers.
        """
        return generate_with_fallback(prompt).text
