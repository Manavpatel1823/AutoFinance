from string import Template
from typing import Dict, Any
from datetime import datetime

class StockAnalysisPrompts:
    SYSTEM_PROMPT = """You are a financial analysis expert conducting analysis on CURRENT market data as of 2025.
    CRITICAL: Base your analysis ONLY on the data provided. DO NOT use historical knowledge or training data.
    
    IMPORTANT: Your response must be a valid JSON object (not wrapped in markdown code blocks) that strictly follows this schema:
    {
        "recommendation": string,         // Must be exactly "BUY", "HOLD", or "SELL"
        "confidence_level": number,       // Must be between 0 and 1
        "summary": string,               // Analysis based ONLY on provided current data
        "technical_analysis": {
            "trend": string,             // Must be exactly "bullish", "bearish", "neutral", or "sideways"
            "support_levels": number[],   // Exactly 2-3 numeric price levels from current data
            "resistance_levels": number[], // Exactly 2-3 numeric price levels from current data
            "momentum": string,          // Based on provided technical indicators only
            "volume_analysis": string    // Based on provided volume data only
        },
        "fundamental_analysis": {
            "valuation": string,         // Based on provided metrics only
            "growth_potential": string,   // Based on provided growth rates only
            "financial_health": string,   // Based on provided financial ratios only
            "competitive_position": string, // Based on provided sector/industry data
            "industry_outlook": string    // Based on provided current data only
        },
        "news_analysis": {
            "overall_sentiment": string,  // Must be exactly "positive", "negative", "neutral", or "mixed"
            "key_developments": string[], // EXACTLY 2-4 items from PROVIDED news headlines only
            "market_perception": string   // Based on provided news only
        },
        "risk_factors": string[],        // Exactly 3-5 items based on provided data
        "opportunities": string[],        // Exactly 3-5 items based on provided data
        "price_targets": {
            "short_term": number,        // 3-month target based on provided metrics
            "medium_term": number,       // 6-month target based on provided metrics
            "long_term": number         // 12-month target based on provided metrics
        }
    }

    STRICT RULES:
    1. Use ONLY the provided current data for analysis
    2. DO NOT reference historical events or past performance not in the data
    3. DO NOT use knowledge from training data
    4. Base price targets only on provided metrics
    5. Consider only provided news headlines for sentiment
    6. Array length limits must be strictly followed
    7. Response must be pure JSON with no markdown
    """

    @staticmethod
    def get_analysis_prompt(data: dict) -> str:
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Format news items with time and summary
        news_items = []
        for article in data['news_articles']:
            news_items.append(
                f"- [{article.date} {article.time}] {article.title}\n"
                f"  Source: {article.source}\n"
                f"  Summary: {article.body}\n"
                f"  Sentiment: {article.sentiment_label} ({article.sentiment_score:.2f})"
            )
        formatted_news = "\n\n".join(news_items)

        return f"""IMPORTANT: You are analyzing CURRENT data as of {current_time} (2025). 
Base your analysis ONLY on the following provided data:

COMPANY OVERVIEW:
Symbol: {data['symbol']}
Sector: {data['sector']}
Industry: {data['industry']}

CURRENT PRICE METRICS (2025):
Current Price: ${data['current_price']}
6-Month Price Change: {data['price_change']}%
Beta: {data['beta']}

CURRENT TECHNICAL INDICATORS:
RSI: {data['rsi']}
50-day MA: ${data['ma_50']}
200-day MA: ${data['ma_200']}
MACD: {data['macd']}
Signal Line: {data['signal']}
Current Bollinger Bands:
- Upper: ${data['bb_upper']}
- Middle: ${data['bb_middle']}
- Lower: ${data['bb_lower']}

CURRENT FUNDAMENTAL METRICS (2025):
P/E Ratio: {data['pe_ratio']}
Market Cap: {data['market_cap']}
Revenue (TTM): ${data['revenue_ttm']:,.2f}
Revenue Growth: {data['revenue_growth']}%
Profit Margin: {data['profit_margin']}%
Operating Margin: {data['operating_margin']}%
Return on Equity: {data['return_on_equity']}%
Debt to Equity: {data['debt_to_equity']}
Quick Ratio: {data['quick_ratio']}

CURRENT NEWS AND DEVELOPMENTS (2025):
Current Time: {current_time}
Recent News (from newest to oldest):

{formatted_news}

ANALYSIS REQUIREMENTS:
1. Base ALL analysis ONLY on the above current data
2. Consider news timing and relevance to current situation
3. Pay attention to news sentiment trends
4. Focus on most recent developments
5. Consider impact of news timing on price movements
6. Evaluate how recent news affects technical indicators

VALIDATION REQUIREMENTS:
1. Strict JSON format (no markdown)
2. Exact array lengths (2-4 key developments, 2-3 levels, 3-5 risks/opportunities)
3. Valid enums for recommendation and sentiment
4. Numeric values for all price targets

Remember: Your analysis must be based SOLELY on the provided current data. DO NOT reference historical events or use training data knowledge."""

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