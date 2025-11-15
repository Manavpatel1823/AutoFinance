from typing import Dict, Any, List, Optional
from datetime import datetime
import logging
from auto_finance.agents.base import BaseAgent
from auto_finance.models.data_models import StockData, NewsArticle
from auto_finance.agents.types import AnalysisRequest, AgentResponse, StockAnalysis
from auto_finance.prompts.stock_analysis_prompt import StockAnalysisPrompts
from auto_finance.tools.market_data import MarketDataTool
from auto_finance.tools.news_data import NewsDataTool
from auto_finance.llm.base import BaseLLMAdapter
from langchain.schema import HumanMessage
from auto_finance.utils.cache import CacheManager

logger = logging.getLogger(__name__)

class StockAnalysisAgent(BaseAgent):
    """Agent for analyzing stocks"""

    def __init__(
        self,
        llm_adapter: BaseLLMAdapter,
        market_tool: MarketDataTool,
        news_tool: NewsDataTool
    ):
        """
        Initialize the stock analysis agent
        
        Args:
            llm_adapter: LLM adapter for text generation
            market_tool: Tool for fetching market data
            news_tool: Tool for fetching news data
        """
        self.llm_adapter = llm_adapter
        self.market_tool = market_tool
        self.news_tool = news_tool
        self.analysis_cache = CacheManager("stock_analysis")  # Use 'stock_analysis' namespace
        logger.info("Initialized StockAnalysisAgent with caching")

    def run(self, request: AnalysisRequest) -> AgentResponse:
        """Run stock analysis"""
        logger.info(f"Starting analysis for {request.symbol}")
        
        # Check if analysis is cached using 'stock_analysis' namespace
        cached_analysis = self.analysis_cache.get(request.symbol, deserializer=StockAnalysis.parse_raw)
        if cached_analysis:
            logger.info(f"Using cached analysis for {request.symbol}")
            return AgentResponse(
                ticker=request.symbol,
                success=True,
                message="Analysis retrieved from cache",
                data=cached_analysis.dict()
            )
        else:
            logger.info(f"No cached analysis found for {request.symbol}")
        
        try:
            # Gather data
            stock_data = self.market_tool.get_stock_data(request.symbol)
            news_articles = self.news_tool.get_stock_news(request.symbol)
            
            # Perform analysis
            analysis = self._analyze_stock(
                symbol=request.symbol,
                stock_data=stock_data,
                news_articles=news_articles
            )
            
            # Cache the new analysis
            self.analysis_cache.set(request.symbol, analysis)
            
            return AgentResponse(
                ticker=request.symbol,
                success=True,
                message="Analysis completed successfully",
                data=analysis.dict()
            )
            
        except Exception as e:
            logger.error(f"Error in stock analysis for {request.symbol}: {str(e)}", exc_info=True)
            return AgentResponse.from_error(str(e), ticker=request.symbol)

    def _gather_stock_data(self, symbol: str) -> StockData:
        """Gather comprehensive stock data"""
        try:
            return self.market_tool.get_stock_data(symbol)
        except Exception as e:
            logging.error(f"Error gathering stock data: {str(e)}")
            raise APIError(f"Failed to fetch stock data: {str(e)}")

    def _gather_news_data(self, symbol: str) -> Dict[str, Any]:
        """Gather and process news data"""
        try:
            news = self.news_tool.get_stock_news(symbol, max_articles=20)
            return {'articles': news}
        except Exception as e:
            logging.error(f"Error gathering news data: {str(e)}")
            raise APIError(f"Failed to fetch news data: {str(e)}")

    def _gather_technical_data(self, symbol: str) -> Dict[str, Any]:
        """Gather technical analysis data"""
        try:
            return self.market_tool.get_technical_indicators(symbol)
        except Exception as e:
            logging.error(f"Error gathering technical data: {str(e)}")
            raise APIError(f"Failed to fetch technical data: {str(e)}")

    def _prepare_prompt_data(self, stock_data: StockData, news_articles: List[NewsArticle]) -> Dict[str, Any]:
        """Prepare data for the prompt"""
        try:
            # Format news headlines with dates
            news_headlines = [
                (article.title, article.pub_date.strftime('%Y-%m-%d %H:%M:%S'))
                for article in news_articles
            ] if news_articles else [("No recent news available", datetime.now().strftime('%Y-%m-%d %H:%M:%S'))]

            # Ensure all required fields have non-None values
            return {
                "symbol": stock_data.symbol,
                "industry": stock_data.industry or "Unknown",
                "current_price": stock_data.current_price,
                "price_change": stock_data.price_change_6m,
                "beta": stock_data.beta or 0.0,
                
                # Technical indicators
                "rsi": stock_data.rsi,
                "ma_50": stock_data.ma_50,
                "ma_200": stock_data.ma_200,
                "macd": self.market_tool.get_technical_indicators(stock_data.symbol)['macd']['macd'],
                "signal": self.market_tool.get_technical_indicators(stock_data.symbol)['macd']['signal'],
                "bb_upper": self.market_tool.get_technical_indicators(stock_data.symbol)['bollinger_bands']['upper'],
                "bb_middle": self.market_tool.get_technical_indicators(stock_data.symbol)['bollinger_bands']['middle'],
                "bb_lower": self.market_tool.get_technical_indicators(stock_data.symbol)['bollinger_bands']['lower'],
                
                # Fundamental metrics
                "pe_ratio": stock_data.pe_ratio,
                "market_cap": self._format_market_cap(stock_data.market_cap),
                "revenue_ttm": stock_data.revenue_ttm or 0.0,
                "revenue_growth": stock_data.revenue_growth or 0.0,
                "profit_margin": stock_data.profit_margin or 0.0,
                "operating_margin": stock_data.operating_margin or 0.0,
                "return_on_equity": stock_data.return_on_equity or 0.0,
                "debt_to_equity": stock_data.debt_to_equity or 0.0,
                "quick_ratio": stock_data.quick_ratio or 0.0,
                
                # News data
                "news_headlines": news_headlines
            }

        except Exception as e:
            logger.error(f"Error preparing prompt data: {str(e)}", exc_info=True)
            raise ValueError(f"Failed to prepare prompt data: {str(e)}")

    def _analyze_stock(self, symbol: str, stock_data: StockData, news_articles: List[NewsArticle]) -> StockAnalysis:
        """Analyze a stock using LLM"""
        try:
            logger.info("Performing comprehensive analysis")
            
            # Prepare data for prompt
            prompt_data = self._prepare_prompt_data(
                stock_data=stock_data,
                news_articles=news_articles
            )
            
            # Get the analysis prompt
            analysis_prompt = StockAnalysisPrompts.get_analysis_prompt(prompt_data)
            logger.info(f"Analysis prompt: {analysis_prompt}")

            # Get LLM response with graceful fallback on quota errors
            try:
                response = self.llm_adapter.invoke(messages=[
                    HumanMessage(content=StockAnalysisPrompts.SYSTEM_PROMPT),
                    HumanMessage(content=analysis_prompt)
                ])
                logger.info(f"LLM response: {response.content}")
                analysis = StockAnalysis.parse_raw(response.content)
            except Exception as e:
                logger.error(f"LLM error, falling back to heuristic analysis: {str(e)}")
                # Minimal heuristic fallback using available data
                tech_trend = "bullish" if stock_data.ma_50 >= stock_data.ma_200 else "bearish"
                analysis = StockAnalysis(
                    recommendation="HOLD",
                    confidence_level=0.3,
                    summary="LLM unavailable (quota or error). Basic heuristic summary based on moving averages and RSI.",
                    technical_analysis={
                        "trend": tech_trend,
                        "support_levels": [float(stock_data.ma_50 or 0), float(stock_data.ma_200 or 0)],
                        "resistance_levels": [float(stock_data.ma_50 or 0), float(stock_data.ma_200 or 0)],
                        "momentum": f"RSI {stock_data.rsi:.1f}",
                        "volume_analysis": "Insufficient data"
                    },
                    fundamental_analysis={
                        "valuation": "N/A" if stock_data.pe_ratio is None else ("attractive" if stock_data.pe_ratio < 20 else "expensive"),
                        "growth_potential": "N/A",
                        "financial_health": "N/A",
                        "competitive_position": "N/A",
                        "industry_outlook": "N/A"
                    },
                    news_analysis={
                        "overall_sentiment": "neutral",
                        "key_developments": [],
                        "market_perception": "N/A"
                    },
                    risk_factors=["LLM unavailable"],
                    opportunities=["Re-run when quota resets"],
                    price_targets={
                        "short_term": float(stock_data.current_price or 0),
                        "medium_term": float(stock_data.current_price or 0),
                        "long_term": float(stock_data.current_price or 0)
                    }
                )
            return analysis
            
        except Exception as e:
            logger.error(f"Error in stock analysis: {str(e)}", exc_info=True)
            raise

    @staticmethod
    def _format_market_cap(market_cap: Optional[float]) -> str:
        """
        Format market cap into human readable string
        
        Args:
            market_cap: Market capitalization value
            
        Returns:
            Formatted string (e.g., "$1.2T" or "$45.6B")
        """
        if market_cap is None:
            return "N/A"
            
        try:
            if market_cap >= 1e12:  # Trillion
                return f"${market_cap/1e12:.1f}T"
            elif market_cap >= 1e9:  # Billion
                return f"${market_cap/1e9:.1f}B"
            elif market_cap >= 1e6:  # Million
                return f"${market_cap/1e6:.1f}M"
            else:
                return f"${market_cap:,.0f}"
        except Exception as e:
            logging.warning(f"Error formatting market cap: {str(e)}")
            return "N/A"