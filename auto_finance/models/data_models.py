from datetime import datetime
from typing import Optional
from pydantic import BaseModel

class NewsArticle(BaseModel):
    """Model for news article data"""
    title: str
    pub_date: datetime
    source: str
    summary: str
    url: Optional[str] = None
    sentiment_score: Optional[float] = None
    sentiment_label: Optional[str] = None

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

class StockData(BaseModel):
    """Model for stock market data"""
    symbol: str
    current_price: float
    price_change_6m: float
    avg_volume: float
    volatility: float
    ma_50: float
    ma_200: float
    rsi: float
    pe_ratio: Optional[float] = None
    market_cap: Optional[float] = None
    dividend_yield: Optional[float] = None
    eps: Optional[float] = None
    revenue_growth: Optional[float] = None
    profit_margin: Optional[float] = None
    operating_margin: Optional[float] = None
    return_on_equity: Optional[float] = None
    debt_to_equity: Optional[float] = None
    quick_ratio: Optional[float] = None
    beta: Optional[float] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    revenue_ttm: Optional[float] = None
    gross_profit_ttm: Optional[float] = None 