from typing import List, Dict, Optional
from datetime import datetime, timedelta
import requests
from pydantic import BaseModel
import logging
from urllib.parse import urlencode

class NewsArticle(BaseModel):
    title: str
    date: str
    time: str
    source: str
    url: Optional[str] = None
    body: Optional[str] = None
    sentiment_score: Optional[float] = None
    sentiment_label: Optional[str] = None
    time_published: Optional[str] = None
    relevance_score: Optional[float] = None

    @property
    def formatted_datetime(self) -> str:
        """Return formatted datetime string"""
        return f"{self.date} {self.time}"

    @property
    def datetime_obj(self) -> Optional[datetime]:
        """Convert time_published to datetime object"""
        try:
            if self.time_published:
                return datetime.strptime(self.time_published, "%Y%m%dT%H%M%S")
            return datetime.strptime(f"{self.date} {self.time}", "%Y-%m-%d %H:%M:%S")
        except Exception:
            return None

    @property
    def is_recent(self) -> bool:
        """Check if news is from the last 6 months"""
        if not self.datetime_obj:
            return False
        
        cutoff_date = datetime.now() - timedelta(days=180)  # 6 months
        return self.datetime_obj > cutoff_date

class NewsDataTool:
    """Tool for fetching and processing financial news data using Alpha Vantage"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://www.alphavantage.co/query"
    
    def get_stock_news(
        self,
        symbol: str,
        max_articles: int = 20,  # Increased to get more candidates
        days_back: int = 180  # 6 months
    ) -> List[NewsArticle]:
        """Fetch and filter recent news using Alpha Vantage News API"""
        params = {
            "function": "NEWS_SENTIMENT",
            "tickers": symbol,
            "apikey": self.api_key,
            "limit": max_articles,
            "sort": "RELEVANCE"
        }
        
        try:
            response = requests.get(
                self.base_url,
                params=params,
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
            
            if "feed" not in data:
                logging.warning(f"No news data found for {symbol}")
                return []
            
            cutoff_date = datetime.now() - timedelta(days=days_back)
            news_list = []
            
            for item in data["feed"]:
                try:
                    # Parse datetime
                    dt = datetime.strptime(
                        item["time_published"],
                        "%Y%m%dT%H%M%S"
                    )
                    
                    # Skip old news
                    if dt < cutoff_date:
                        continue
                    
                    # Get sentiment data
                    sentiment_score = 0.0
                    sentiment_label = "neutral"
                    
                    if "overall_sentiment_score" in item:
                        try:
                            sentiment_score = float(item["overall_sentiment_score"])
                            if sentiment_score > 0.25:
                                sentiment_label = "positive"
                            elif sentiment_score < -0.25:
                                sentiment_label = "negative"
                        except (ValueError, TypeError):
                            pass
                    
                    article = NewsArticle(
                        title=item["title"],
                        date=dt.strftime("%Y-%m-%d"),
                        time=dt.strftime("%H:%M:%S"),
                        source=item["source"],
                        url=item.get("url"),
                        body=self.truncate_text(item.get("summary", "")),
                        sentiment_score=sentiment_score,
                        sentiment_label=sentiment_label,
                        time_published=item["time_published"],
                        relevance_score=float(item.get("relevance_score", 0.0))
                    )
                    
                    # Only add recent articles
                    if article.is_recent:
                        news_list.append(article)
                    
                except Exception as e:
                    logging.error(f"Error parsing news item: {str(e)}")
                    continue
            
            # Sort by date (newest first) and relevance
            news_list.sort(
                key=lambda x: (
                    x.datetime_obj or datetime.min,
                    x.relevance_score or 0.0
                ),
                reverse=True
            )
            
            return news_list[:max_articles]
            
        except requests.exceptions.RequestException as e:
            logging.error(f"API request failed: {str(e)}")
            return []
        except Exception as e:
            logging.error(f"Error processing news data: {str(e)}")
            return []

    @staticmethod
    def truncate_text(text: str, max_length: int = 200) -> str:
        """Truncate text to specified length"""
        if not text:
            return ""
        if len(text) <= max_length:
            return text
        return text[:max_length-3] + "..."