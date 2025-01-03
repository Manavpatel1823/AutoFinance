from string import Template
from typing import Dict, Any
from datetime import datetime

class StockAnalysisPrompts:
    SYSTEM_PROMPT = """You are a financial analysis expert. Analyze the given stock data and provide recommendations.
    Consider the timing and relevancy of news when making your analysis - recent news (within 24 hours) should have more weight than older news.
    
    IMPORTANT: Your response must be a valid JSON object (not wrapped in markdown code blocks) that strictly follows this schema:
    {
        "recommendation": string,         // Must be exactly "BUY", "HOLD", or "SELL"
        "confidence_level": number,       // Must be between 0 and 1
        "summary": string,               // Brief analysis summary (max 200 words)
        "technical_analysis": {
            "trend": string,             // Must be exactly "bullish", "bearish", "neutral", or "sideways"
            "support_levels": number[],   // Exactly 2-3 numeric price levels
            "resistance_levels": number[], // Exactly 2-3 numeric price levels
            "momentum": string,          // Brief momentum analysis
            "volume_analysis": string    // Brief volume analysis
        },
        "fundamental_analysis": {
            "valuation": string,         // Valuation assessment
            "growth_potential": string,   // Growth analysis
            "financial_health": string,   // Financial health analysis
            "competitive_position": string, // Market position analysis
            "industry_outlook": string    // Industry trend analysis
        },
        "news_analysis": {
            "overall_sentiment": string,  // Must be exactly "positive", "negative", "neutral", or "mixed"
            "key_developments": string[], // CRITICAL: You must provide EXACTLY 0-4 most important recent events. 
            "market_perception": string   // Market sentiment summary
        },
        "risk_factors": string[],        // Exactly 3-5 key risks
        "opportunities": string[],        // Exactly 3-5 key opportunities
        "price_targets": {
            "short_term": number,        // 3-month target price
            "medium_term": number,       // 6-month target price
            "long_term": number         // 12-month target price
        }
    }

    STRICT VALIDATION RULES:
    1. Response must be pure JSON (no markdown, no code blocks)
    2. All string values must be properly quoted
    3. All arrays must use square brackets []
    4. All numbers must be numeric (no currency symbols, no commas)
    5. All fields are required and must match the types specified
    6. Array length limits must be strictly followed
    7. For key_developments: YOU MUST ALWAYS INCLUDE AT LEAST 2 ITEMS, even if using general market context
    """

    @staticmethod
    def get_analysis_prompt(data: dict) -> str:
        current_time = datetime.now()
        
        # Format news with timing context
        news_section = []
        for headline in data['news_headlines']:
            try:
                # Extract timestamp if it exists in the headline tuple
                if isinstance(headline, tuple):
                    news_text, timestamp = headline
                    dt = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
                    time_ago = current_time - dt
                    
                    if time_ago.days == 0:
                        if time_ago.seconds < 3600:
                            timing = "VERY RECENT"
                        elif time_ago.seconds < 43200:
                            timing = "TODAY"
                        else:
                            timing = "TODAY (EARLIER)"
                    elif time_ago.days == 1:
                        timing = "YESTERDAY"
                    elif time_ago.days < 7:
                        timing = f"{time_ago.days} DAYS AGO"
                    else:
                        timing = "OLDER"
                    
                    news_section.append(f"- [{timing}] {news_text}")
                else:
                    news_section.append(f"- {headline}")
            except Exception:
                news_section.append(f"- {headline}")

        return f"""Analyze this stock data and provide a response in the exact JSON format specified.
CRITICAL: Your response must strictly follow the schema, especially the array length limits:
- key_developments: EXACTLY 2-4 most important events (prioritize recent news)
- support/resistance levels: EXACTLY 2-3 levels each
- risk_factors and opportunities: EXACTLY 3-5 items each

CURRENT TIME: {current_time.strftime("%Y-%m-%d %H:%M:%S")}

COMPANY OVERVIEW:
Symbol: {data['symbol']}

Industry: {data['industry']}

PRICE METRICS:
Current Price: ${data['current_price']}
6-Month Price Change: {data['price_change']}%
Beta: {data['beta']}

TECHNICAL INDICATORS:
RSI: {data['rsi']}
50-day MA: ${data['ma_50']}
200-day MA: ${data['ma_200']}
MACD: {data['macd']}
Signal Line: {data['signal']}
Bollinger Bands:
- Upper: ${data['bb_upper']}
- Middle: ${data['bb_middle']}
- Lower: ${data['bb_lower']}

FUNDAMENTAL METRICS:
P/E Ratio: {data['pe_ratio']}
Market Cap: {data['market_cap']}
Revenue (TTM): ${data['revenue_ttm']:,.2f}
Revenue Growth: {data['revenue_growth']}%
Profit Margin: {data['profit_margin']}%
Operating Margin: {data['operating_margin']}%
Return on Equity: {data['return_on_equity']}%
Debt to Equity: {data['debt_to_equity']}
Quick Ratio: {data['quick_ratio']}

RECENT NEWS (with timing and sentiment):
{chr(10).join(news_section)}

ANALYSIS REQUIREMENTS:
1. Consider news timing - very recent news (< 24h) should have more impact
2. Evaluate news sentiment trends over time
3. Analyze all provided metrics comprehensively
4. Consider both technical and fundamental factors
5. Provide realistic price targets based on analysis
6. STRICTLY follow array length limits in the schema
7. Consider market hours and timing of news relative to trading

Remember: Response must be pure JSON matching the exact schema specified, with no markdown formatting or code blocks."""

    @staticmethod
    def _format_news_time_relevance(article_time: str, current_time: datetime) -> str:
        """Helper method to indicate news timing relevance"""
        article_dt = datetime.strptime(article_time, "%Y-%m-%d %H:%M:%S")
        delta = current_time - article_dt
        
        if delta.days == 0:
            if delta.seconds < 3600:
                return "very recent"
            elif delta.seconds < 43200:  # 12 hours
                return "today"
            else:
                return "today (earlier)"
        elif delta.days == 1:
            return "yesterday"
        elif delta.days < 7:
            return f"{delta.days} days ago"
        else:
            return "over a week ago"