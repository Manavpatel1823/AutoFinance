from typing import Dict, Any, Optional, List
import yfinance as yf
import finnhub
import pandas as pd
from datetime import datetime, timedelta
import logging
from pydantic import BaseModel
from auto_finance.exceptions import APIError
import numpy as np
from auto_finance.models.data_models import StockData

logger = logging.getLogger(__name__)

class StockData(BaseModel):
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

class MarketDataTool:
    """Market data tool using Finnhub with Yahoo Finance fallback"""
    
    def __init__(self, finnhub_client: finnhub.Client):
        self.finnhub_client = finnhub_client
        self.cache = {}
        self.cache_duration = timedelta(minutes=15)
        logger.info("Initialized MarketDataTool with Finnhub and Yahoo Finance fallback")

    def get_stock_data(self, symbol: str) -> StockData:
        """Get stock data from Finnhub with Yahoo Finance fallback"""
        try:
            # Check cache first
            if self._is_cached(symbol):
                logger.debug(f"Returning cached data for {symbol}")
                return self.cache[symbol]['data']

            logger.info(f"Fetching stock data for {symbol}")
            
            try:
                # Try Finnhub first
                data = self._get_finnhub_data(symbol)
                logger.info(f"Successfully fetched Finnhub data for {symbol}")
            except Exception as e:
                logger.warning(f"Finnhub data fetch failed, falling back to Yahoo: {str(e)}")
                data = self._get_yahoo_data(symbol)
                logger.info(f"Successfully fetched Yahoo data for {symbol}")
            
            # Cache the result
            self._cache_data(symbol, data)
            return data

        except Exception as e:
            logger.error(f"Failed to fetch data for {symbol}: {str(e)}", exc_info=True)
            raise APIError(f"Failed to fetch market data: {str(e)}")

    def _get_finnhub_data(self, symbol: str) -> StockData:
        """Fetch comprehensive data from Finnhub using free tier endpoints"""
        try:
            # Get basic quote (free)
            quote = self.finnhub_client.quote(symbol)
            
            # Get company profile (free)
            profile = self.finnhub_client.company_profile2(symbol=symbol)
            
            # Get basic financials (free)
            financials = self.finnhub_client.company_basic_financials(symbol, 'all')
            
            if not all([quote, profile, financials]):
                raise ValueError("Incomplete data from Finnhub")

            # Get technical data from Yahoo since candles are limited in Finnhub free tier
            try:
                stock = yf.Ticker(symbol)
                hist = stock.history(period="1y")
                technical_data = self._calculate_technical_indicators(hist)
            except Exception as e:
                logger.warning(f"Failed to get technical data from Yahoo: {str(e)}")
                technical_data = {
                    'volatility': 0.0,
                    'ma_50': 0.0,
                    'ma_200': 0.0,
                    'rsi': 50.0
                }

            # Extract metrics from financials
            metrics = financials.get('metric', {})
            
            return StockData(
                symbol=symbol,
                current_price=quote['c'],
                price_change_6m=quote.get('dp', 0.0),  # Use Finnhub's percent change
                avg_volume=quote.get('av', 0.0),
                volatility=technical_data['volatility'],
                ma_50=technical_data['ma_50'],
                ma_200=technical_data['ma_200'],
                rsi=technical_data['rsi'],
                pe_ratio=metrics.get('peNormalizedAnnual'),
                market_cap=profile.get('marketCapitalization'),
                dividend_yield=metrics.get('dividendYieldIndicatedAnnual'),
                eps=metrics.get('epsNormalizedAnnual'),
                revenue_growth=metrics.get('revenueGrowth'),
                profit_margin=metrics.get('netProfitMargin'),
                operating_margin=metrics.get('operatingMargin'),
                return_on_equity=metrics.get('roeRfy'),
                debt_to_equity=metrics.get('totalDebtToEquityQuarterly'),
                quick_ratio=metrics.get('quickRatioQuarterly'),
                beta=metrics.get('beta'),
                sector=profile.get('finnhubIndustry'),
                industry=profile.get('finnhubIndustry'),
                revenue_ttm=metrics.get('revenueTTM'),
                gross_profit_ttm=metrics.get('grossMarginTTM')
            )

        except Exception as e:
            logger.error(f"Error in Finnhub data fetch: {str(e)}", exc_info=True)
            raise

    def _get_yahoo_data(self, symbol: str) -> StockData:
        """Fetch comprehensive data from Yahoo Finance"""
        try:
            logger.debug(f"Fetching Yahoo Finance data for {symbol}")
            stock = yf.Ticker(symbol)
            info = stock.info
            hist = stock.history(period="1y")
            
            if hist.empty:
                raise ValueError(f"No historical data available for {symbol}")

            # Calculate technical indicators
            technical_data = self._calculate_technical_indicators(hist)
            
            # Calculate financial metrics
            try:
                revenue_growth = self._calculate_revenue_growth(stock)
                logger.debug(f"Revenue growth for {symbol}: {revenue_growth}")
            except Exception as e:
                logger.warning(f"Failed to calculate revenue growth for {symbol}: {str(e)}")
                revenue_growth = None

            # Get sector information from Yahoo Finance info
            sector = info.get('sector', 'Unknown')
            
            return StockData(
                symbol=symbol,
                current_price=info.get('currentPrice', hist['Close'].iloc[-1]),
                price_change_6m=self._calculate_price_change(hist),
                avg_volume=info.get('averageVolume', hist['Volume'].mean()),
                volatility=technical_data['volatility'],
                ma_50=technical_data['ma_50'],
                ma_200=technical_data['ma_200'],
                rsi=technical_data['rsi'],
                pe_ratio=info.get('forwardPE'),
                market_cap=info.get('marketCap'),
                dividend_yield=info.get('dividendYield'),
                eps=info.get('trailingEps'),
                revenue_growth=revenue_growth,
                profit_margin=info.get('profitMargins', 0.0) * 100 if info.get('profitMargins') else None,
                operating_margin=info.get('operatingMargins', 0.0) * 100 if info.get('operatingMargins') else None,
                return_on_equity=info.get('returnOnEquity', 0.0) * 100 if info.get('returnOnEquity') else None,
                debt_to_equity=info.get('debtToEquity'),
                quick_ratio=info.get('quickRatio'),
                beta=info.get('beta'),
                sector=sector,
                industry=info.get('industry'),
                revenue_ttm=info.get('totalRevenue'),
                gross_profit_ttm=info.get('grossProfits')
            )

        except Exception as e:
            logger.error(f"Error in Yahoo Finance data fetch: {str(e)}", exc_info=True)
            raise

    def _calculate_technical_indicators(self, hist: pd.DataFrame) -> Dict[str, float]:
        """Calculate technical indicators from historical data"""
        try:
            closes = hist['Close']
            return {
                'ma_50': closes.tail(50).mean(),
                'ma_200': closes.tail(200).mean(),
                'rsi': self._calculate_rsi(closes),
                'volatility': closes.pct_change().std() * 100
            }
        except Exception as e:
            logger.error(f"Error calculating technical indicators: {str(e)}")
            return {
                'ma_50': 0.0,
                'ma_200': 0.0,
                'rsi': 50.0,
                'volatility': 0.0
            }

    def get_technical_indicators(self, symbol: str) -> Dict[str, Any]:
        """Get additional technical indicators"""
        try:
            logger.debug(f"Calculating technical indicators for {symbol}")
            stock = yf.Ticker(symbol)
            hist = stock.history(period="6mo")
            
            if hist.empty:
                raise ValueError(f"No historical data available for {symbol}")
            
            # Calculate MACD
            exp1 = hist['Close'].ewm(span=12, adjust=False).mean()
            exp2 = hist['Close'].ewm(span=26, adjust=False).mean()
            macd = exp1 - exp2
            signal = macd.ewm(span=9, adjust=False).mean()
            
            # Calculate Bollinger Bands
            ma20 = hist['Close'].rolling(window=20).mean()
            std20 = hist['Close'].rolling(window=20).std()
            
            return {
                'macd': {
                    'macd': macd.iloc[-1],
                    'signal': signal.iloc[-1],
                    'histogram': macd.iloc[-1] - signal.iloc[-1]
                },
                'bollinger_bands': {
                    'upper': ma20.iloc[-1] + (std20.iloc[-1] * 2),
                    'middle': ma20.iloc[-1],
                    'lower': ma20.iloc[-1] - (std20.iloc[-1] * 2)
                }
            }
        except Exception as e:
            logger.error(f"Error calculating technical indicators: {str(e)}", exc_info=True)
            return {
                'macd': {'macd': 0, 'signal': 0, 'histogram': 0},
                'bollinger_bands': {'upper': 0, 'middle': 0, 'lower': 0}
            }

    def _calculate_rsi(self, prices: pd.Series, periods: int = 14) -> float:
        """Calculate RSI from price series"""
        try:
            delta = prices.diff()
            gains = delta.where(delta > 0, 0.0)
            losses = -delta.where(delta < 0, 0.0)
            
            avg_gains = gains.rolling(window=periods).mean()
            avg_losses = losses.rolling(window=periods).mean()
            
            rs = avg_gains / avg_losses
            rsi = 100 - (100 / (1 + rs))
            
            return float(rsi.iloc[-1])
        except Exception as e:
            logger.warning(f"Error calculating RSI: {str(e)}")
            return 50.0

    def _calculate_revenue_growth(self, stock: yf.Ticker) -> Optional[float]:
        """Calculate revenue growth from quarterly financials"""
        try:
            financials = stock.quarterly_financials
            if financials.empty:
                return None
                
            if 'Total Revenue' in financials.index:
                revenues = financials.loc['Total Revenue']
                if len(revenues) >= 4:
                    current = revenues.iloc[0]
                    year_ago = revenues.iloc[3]
                    if year_ago != 0:
                        return ((current - year_ago) / year_ago) * 100
            return None
        except Exception as e:
            logger.warning(f"Error calculating revenue growth: {str(e)}")
            return None

    def _calculate_price_change(self, hist: pd.DataFrame) -> float:
        """Calculate 6-month price change percentage"""
        try:
            if len(hist) >= 126:  # Approximately 6 months of trading days
                start_price = hist['Close'].iloc[-126]
                end_price = hist['Close'].iloc[-1]
                return ((end_price - start_price) / start_price) * 100
            return 0.0
        except Exception as e:
            logger.warning(f"Error calculating price change: {str(e)}")
            return 0.0

    def _is_cached(self, symbol: str) -> bool:
        """Check if we have fresh cached data"""
        if symbol not in self.cache:
            return False
        age = datetime.now() - self.cache[symbol]['timestamp']
        return age < self.cache_duration

    def _cache_data(self, symbol: str, data: StockData):
        """Cache the stock data"""
        self.cache[symbol] = {
            'data': data,
            'timestamp': datetime.now()
        }