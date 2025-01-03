from typing import List, Dict, Optional, Any
from datetime import datetime, timedelta
import yfinance as yf
import finnhub
import logging
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import numpy as np
from auto_finance.exceptions import APIError
from auto_finance.utils.cache import CacheManager
import json
from auto_finance.models.data_models import NewsArticle

logger = logging.getLogger(__name__)

class NewsArticle(BaseModel):
    title: str
    pub_date: datetime
    source: str
    summary: str
    url: Optional[str] = None
    sentiment_score: Optional[float] = None
    sentiment_label: Optional[str] = None

class NewsDataTool:
    """News data tool using Finnhub with Yahoo Finance fallback"""
    
    def __init__(self, finnhub_client: finnhub.Client):
        logger.info("Initializing NewsDataTool")
        self.finnhub_client = finnhub_client
        self.cache = CacheManager("news")
        
        # Initialize FinBERT
        try:
            logger.info("Loading FinBERT model and tokenizer...")
            self.finbert = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
            self.tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            self.labels = ["negative", "neutral", "positive"]
            logger.info("Successfully loaded FinBERT model and tokenizer")
        except Exception as e:
            logger.error(f"Failed to load FinBERT model: {str(e)}")
            self.finbert = None
            self.tokenizer = None

    def get_stock_news(
        self,
        symbol: str,
        max_articles: int = 15,
        days_back: int = 180
    ) -> List[NewsArticle]:
        """Get news with caching"""
        logger.info(f"Fetching news for {symbol}")
        
        try:
            # Check cache first
            cached_news = self.cache.get(
                symbol,
                lambda data: [NewsArticle(**article) for article in data]
            )
            
            if cached_news:
                return cached_news

            # Fetch fresh data
            try:
                news_list = self._get_finnhub_news(symbol, days_back)
                logger.info(f"Successfully retrieved {len(news_list)} articles from Finnhub")
            except Exception as e:
                logger.warning(f"Finnhub news fetch failed, falling back to Yahoo: {str(e)}")
                news_list = self._get_yahoo_news(symbol, days_back)
                logger.info(f"Retrieved {len(news_list)} articles from Yahoo")

            # Process articles
            for article in news_list:
                if not article.sentiment_score:
                    text = f"{article.title} {article.summary}"
                    sentiment_score, sentiment_label = self._analyze_sentiment(text)
                    article.sentiment_score = sentiment_score
                    article.sentiment_label = sentiment_label

            # Sort by date and filter
            news_list.sort(key=lambda x: x.pub_date, reverse=True)
            filtered_news = news_list[:max_articles]
            
            # Update cache
            self.cache.set(symbol, [json.loads(article.json()) for article in filtered_news])
            
            return filtered_news

        except Exception as e:
            logger.error(f"Failed to fetch news for {symbol}: {str(e)}", exc_info=True)
            return []

    def _get_finnhub_news(self, symbol: str, days_back: int) -> List[NewsArticle]:
        """Fetch news from Finnhub using free tier endpoint"""
        logger.info(f"Fetching Finnhub news for {symbol}")
        
        try:
            # Calculate time range
            end_timestamp = int(datetime.now().timestamp())
            start_timestamp = int((datetime.now() - timedelta(days=days_back)).timestamp())
            
            # Get news from Finnhub (free endpoint)
            news_data = self.finnhub_client.company_news(
                symbol, 
                _from=datetime.fromtimestamp(start_timestamp).strftime('%Y-%m-%d'),
                to=datetime.fromtimestamp(end_timestamp).strftime('%Y-%m-%d')
            )
            
            if not news_data:
                logger.warning(f"No Finnhub news data found for {symbol}")
                return []
            
            news_list = []
            for item in news_data:
                try:
                    article = NewsArticle(
                        title=item.get('headline', ''),
                        pub_date=datetime.fromtimestamp(item.get('datetime', 0)),
                        source=item.get('source', 'Unknown'),
                        summary=item.get('summary', ''),
                        url=item.get('url')
                    )
                    news_list.append(article)
                except Exception as e:
                    logger.error(f"Error processing Finnhub news item: {str(e)}")
                    continue
            
            return news_list
                
        except Exception as e:
            logger.error(f"Error in Finnhub news fetch: {str(e)}")
            raise

    def _get_yahoo_news(self, symbol: str, days_back: int) -> List[NewsArticle]:
        """Fetch news from Yahoo Finance as fallback"""
        logger.info(f"Fetching Yahoo Finance news for {symbol}")
        
        try:
            stock = yf.Ticker(symbol)
            news_data = stock.news
            
            if not news_data:
                logger.warning(f"No Yahoo news data found for {symbol}")
                return []
            
            news_list = []
            cutoff_date = datetime.now() - timedelta(days=days_back)
            
            for item in news_data:
                try:
                    dt = datetime.fromtimestamp(item.get('providerPublishTime', 0))
                    if dt < cutoff_date:
                        continue
                        
                    article = NewsArticle(
                        title=item.get('title', ''),
                        pub_date=dt,
                        source=item.get('publisher', 'Unknown'),
                        summary=self._truncate_text(item.get('summary', '')),
                        url=item.get('link')
                    )
                    news_list.append(article)
                        
                except Exception as e:
                    logger.error(f"Error processing Yahoo news item: {str(e)}")
                    continue
            
            return news_list
                
        except Exception as e:
            logger.error(f"Error in Yahoo Finance news fetch: {str(e)}")
            raise

    def _analyze_sentiment(self, text: str) -> tuple[float, str]:
        """Analyze sentiment using FinBERT"""
        try:
            if not self.finbert or not self.tokenizer:
                logger.warning("FinBERT not initialized, returning neutral sentiment")
                return 0.0, 'neutral'

            logger.debug("Performing sentiment analysis with FinBERT")
            inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
            
            with torch.no_grad():
                outputs = self.finbert(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                
            scores = predictions.numpy()[0]
            label_idx = np.argmax(scores)
            label = self.labels[label_idx]
            
            if label == "positive":
                score = scores[2]
            elif label == "negative":
                score = -scores[0]
            else:
                score = 0.0
            
            logger.debug(f"Sentiment analysis complete: {label} ({score:.2f})")
            return score, label
            
        except Exception as e:
            logger.error(f"Error in sentiment analysis: {str(e)}", exc_info=True)
            return 0.0, 'neutral'

    @staticmethod
    def truncate_text(text: str, max_length: int = 200) -> str:
        """Truncate text to specified length"""
        if not text:
            return ""
        if len(text) <= max_length:
            return text
        return text[:max_length-3] + "..."

    def _is_cached(self, symbol: str) -> bool:
        """Check if we have fresh cached data"""
        if symbol not in self.cache:
            return False
        age = datetime.now() - self.cache[symbol]['timestamp']
        return age < self.cache_duration

    def _cache_data(self, symbol: str, data: List[NewsArticle]):
        """Cache the news data"""
        self.cache[symbol] = {
            'data': data,
            'timestamp': datetime.now()
        }

    def _parse_yahoo_news(self, news_item: Dict[str, Any]) -> Optional[NewsArticle]:
        """Parse a Yahoo Finance news item into our NewsArticle format"""
        try:
            content = news_item.get('content', {})
            
            # Parse the ISO format date string
            pub_date = datetime.strptime(content.get('pubDate', ''), "%Y-%m-%dT%H:%M:%SZ")
            
            return NewsArticle(
                title=content.get('title', ''),
                pub_date=pub_date,
                source=content.get('provider', {}).get('displayName', 'Unknown'),
                summary=content.get('summary', ''),
                url=content.get('canonicalUrl', {}).get('url')
            )
        except Exception as e:
            logger.warning(f"Failed to parse news item: {str(e)}")
            return None

    def filter_and_sort_news(self, news_items: List[Dict[str, Any]]) -> List[NewsArticle]:
        """Filter out old news and sort by publication date"""
        logger.info(f"Processing {len(news_items)} news items")
        
        # Calculate cutoff date (6 months ago)
        cutoff_date = datetime.now() - timedelta(days=180)
        
        # Parse and filter news items
        articles = []
        for item in news_items:
            article = self._parse_yahoo_news(item)
            if article and article.pub_date > cutoff_date:
                articles.append(article)
        
        # Sort by publication date, newest first
        articles.sort(key=lambda x: x.pub_date, reverse=True)
        
        logger.info(f"Returning {len(articles)} filtered news articles")
        return articles

    def process_news(self, news_items: List[Dict[str, Any]], max_items: int = 20) -> List[NewsArticle]:
        """Process news items with filtering, sorting, and limiting"""
        filtered_articles = self.filter_and_sort_news(news_items)
        return filtered_articles[:max_items]