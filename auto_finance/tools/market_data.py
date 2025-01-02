from typing import Dict, Optional, Any
import yfinance as yf
import pandas as pd
from pydantic import BaseModel
import requests
import logging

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
    
    # New Alpha Vantage fields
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
    """Tool for fetching and processing market data"""
    
    def __init__(self, alpha_vantage_key: str):
        self.alpha_vantage_key = alpha_vantage_key
        self.base_url = "https://www.alphavantage.co/query"

    def get_stock_data(self, symbol: str, period: str = "6mo") -> StockData:
        """
        Fetch stock data using yfinance API
        
        Args:
            symbol: Stock ticker symbol
            period: Time period for historical data
            
        Returns:
            StockData object containing processed market data
        """
        # Get basic market data from yfinance
        metrics = self._get_yfinance_data(symbol, period)
        
        # Enhance with Alpha Vantage fundamental data
        alpha_vantage_data = self._get_alpha_vantage_data(symbol)
        metrics.update(alpha_vantage_data)
        
        return StockData(**metrics)

    def _get_yfinance_data(self, symbol: str, period: str = "6mo") -> Dict[str, Any]:
        """Fetch basic market data using yfinance"""
        try:
            stock = yf.Ticker(symbol)
            hist = stock.history(period=period)
            
            if hist.empty:
                raise ValueError(f"No historical data found for {symbol}")
            
            current_price = hist['Close'].iloc[-1]
            
            # Calculate key metrics
            metrics = {
                'symbol': symbol,
                'current_price': current_price,
                'price_change_6m': (
                    (current_price - hist['Close'].iloc[0]) / hist['Close'].iloc[0]
                ) * 100,
                'avg_volume': hist['Volume'].mean(),
                'volatility': hist['Close'].pct_change().std() * 100,
                'ma_50': hist['Close'].rolling(window=50).mean().iloc[-1],
                'ma_200': hist['Close'].rolling(window=200).mean().iloc[-1],
                'rsi': self._calculate_rsi(hist['Close']).iloc[-1]
            }
            
            # Get additional financial data
            try:
                info = stock.info
                metrics.update({
                    'pe_ratio': info.get('forwardPE'),
                    'market_cap': info.get('marketCap'),
                    'dividend_yield': info.get('dividendYield'),
                    'eps': info.get('trailingEps')
                })
            except Exception as e:
                logging.warning(f"Error fetching additional yfinance data: {str(e)}")
            
            return metrics
            
        except Exception as e:
            logging.error(f"Error in yfinance data fetch: {str(e)}")
            raise

    def _get_alpha_vantage_data(self, symbol: str) -> Dict[str, Any]:
        """Fetch fundamental data from Alpha Vantage"""
        try:
            # Get company overview
            overview = self._fetch_alpha_vantage(
                function="OVERVIEW",
                symbol=symbol
            )
            
            # Get income statement
            income = self._fetch_alpha_vantage(
                function="INCOME_STATEMENT",
                symbol=symbol
            )
            
            return {
                'sector': overview.get('Sector'),
                'industry': overview.get('Industry'),
                'beta': float(overview.get('Beta', 0)),
                'profit_margin': float(overview.get('ProfitMargin', 0)) * 100,
                'operating_margin': float(overview.get('OperatingMarginTTM', 0)) * 100,
                'return_on_equity': float(overview.get('ReturnOnEquityTTM', 0)) * 100,
                'revenue_ttm': float(overview.get('RevenueTTM', 0)),
                'revenue_growth': self._calculate_revenue_growth(income),
                'debt_to_equity': float(overview.get('DebtToEquityRatio', 0)),
                'quick_ratio': float(overview.get('QuickRatio', 0))
            }
            
        except Exception as e:
            logging.error(f"Error fetching Alpha Vantage data: {str(e)}")
            return {}

    def _fetch_alpha_vantage(self, function: str, **params) -> Dict:
        """Make request to Alpha Vantage API"""
        params.update({
            'function': function,
            'apikey': self.alpha_vantage_key
        })
        
        response = requests.get(self.base_url, params=params, timeout=10)
        response.raise_for_status()
        return response.json()

    def _calculate_revenue_growth(self, income_data: Dict) -> float:
        """Calculate year-over-year revenue growth"""
        try:
            annual_reports = income_data.get('annualReports', [])
            if len(annual_reports) >= 2:
                current_revenue = float(annual_reports[0]['totalRevenue'])
                prev_revenue = float(annual_reports[1]['totalRevenue'])
                return ((current_revenue - prev_revenue) / prev_revenue) * 100
        except Exception as e:
            logging.warning(f"Error calculating revenue growth: {str(e)}")
        return 0.0

    def get_technical_indicators(self, symbol: str) -> Dict[str, Any]:
        """Get technical indicators for the stock"""
        try:
            stock = yf.Ticker(symbol)
            hist = stock.history(period="6mo")
            
            if hist.empty:
                return {}
            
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
            logging.error(f"Error calculating technical indicators: {str(e)}")
            return {}

    @staticmethod
    def _calculate_rsi(prices: pd.Series, periods: int = 14) -> pd.Series:
        """Calculate Relative Strength Index"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=periods).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=periods).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))