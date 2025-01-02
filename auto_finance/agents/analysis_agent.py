from typing import Dict, List, Any, Optional
from datetime import datetime
import logging
from langchain_core.messages import HumanMessage

from auto_finance.agents.base import BaseAgent
from auto_finance.agents.types import (
    AnalysisRequest,
    StockAnalysis,
    AnalysisMetrics,
    AgentResponse
)
from auto_finance.tools.market_data import MarketDataTool, StockData
from auto_finance.tools.news_data import NewsDataTool
from auto_finance.prompts.stock_analysis_prompt import StockAnalysisPrompts
from auto_finance.exceptions import APIError

class StockAnalysisAgent(BaseAgent):
    """Agent for analyzing stocks and providing recommendations"""
    
    def __init__(
        self,
        llm_adapter,
        market_tool: MarketDataTool,
        news_tool: NewsDataTool,
        *args,
        **kwargs
    ):
        super().__init__(llm_adapter, *args, **kwargs)
        self.market_tool = market_tool
        self.news_tool = news_tool

    def run(self, request: AnalysisRequest) -> AgentResponse:
        """
        Run stock analysis
        
        Args:
            request: Analysis request parameters
            
        Returns:
            AgentResponse containing analysis results
        """
        try:
            # Gather data
            stock_data = self._gather_stock_data(request.symbol)
            news_data = self._gather_news_data(request.symbol)
            technical_data = self._gather_technical_data(request.symbol)
            
            # Perform analysis
            analysis = self._analyze_stock(
                request,
                stock_data,
                news_data,
                technical_data
            )
            
            return AgentResponse(
                success=True,
                message="Analysis completed successfully",
                data=analysis.dict()
            )
            
        except Exception as e:
            logging.error(f"Error in stock analysis: {str(e)}")
            return AgentResponse(
                success=False,
                message="Analysis failed",
                error=str(e)
            )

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

    def _prepare_prompt_data(
        self,
        request: AnalysisRequest,
        stock_data: StockData,
        news_data: Dict[str, Any],
        technical_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Prepare data for prompt template"""
        return {
            'symbol': request.symbol,
            'sector': stock_data.sector,
            'industry': stock_data.industry,
            'current_price': f"{stock_data.current_price:.2f}",
            'price_change': f"{stock_data.price_change_6m:.1f}",
            'beta': f"{stock_data.beta:.2f}",
            'rsi': f"{stock_data.rsi:.1f}",
            'ma_50': f"{stock_data.ma_50:.2f}",
            'ma_200': f"{stock_data.ma_200:.2f}",
            'macd': technical_data.get('macd', {}).get('macd', 'N/A'),
            'signal': technical_data.get('macd', {}).get('signal', 'N/A'),
            'bb_upper': technical_data.get('bollinger_bands', {}).get('upper', 'N/A'),
            'bb_middle': technical_data.get('bollinger_bands', {}).get('middle', 'N/A'),
            'bb_lower': technical_data.get('bollinger_bands', {}).get('lower', 'N/A'),
            'pe_ratio': stock_data.pe_ratio,
            'market_cap': self._format_market_cap(stock_data.market_cap),
            'revenue_ttm': stock_data.revenue_ttm,
            'revenue_growth': stock_data.revenue_growth,
            'profit_margin': stock_data.profit_margin,
            'operating_margin': stock_data.operating_margin,
            'return_on_equity': stock_data.return_on_equity,
            'debt_to_equity': stock_data.debt_to_equity,
            'quick_ratio': stock_data.quick_ratio,
            'news_articles': news_data.get('articles', []),
            'current_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    def _analyze_stock(
        self,
        request: AnalysisRequest,
        stock_data: StockData,
        news_data: Dict[str, Any],
        technical_data: Dict[str, Any]
    ) -> StockAnalysis:
        """Perform comprehensive stock analysis"""
        try:
            # Prepare prompt data
            prompt_data = self._prepare_prompt_data(
                request, stock_data, news_data, technical_data
            )
            
            # Get prompts
            system_prompt = StockAnalysisPrompts.SYSTEM_PROMPT
            analysis_prompt = StockAnalysisPrompts.get_analysis_prompt(prompt_data)
            
            print("** PROMPT **")
            print(system_prompt)
            print(analysis_prompt)
            print("** END PROMPT **")
            # Get LLM analysis
            messages = [
                HumanMessage(content=system_prompt),
                HumanMessage(content=analysis_prompt)
            ]
            

            response = self.llm.invoke(messages)
            print("** RESPONSE **")
            print(response.content)
            print("** END RESPONSE **")
            # Parse and validate response
            try:
                analysis = StockAnalysis.parse_raw(response.content)
                return analysis
            except Exception as e:
                logging.error(f"Failed to parse LLM response: {str(e)}")
                raise ValueError(f"Invalid LLM response format: {str(e)}")
                
        except Exception as e:
            logging.error(f"Error in stock analysis: {str(e)}")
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