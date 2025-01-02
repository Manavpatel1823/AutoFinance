from dependency_injector import containers, providers
from auto_finance.config.settings import load_config
from auto_finance.agents.analysis_agent import StockAnalysisAgent
from auto_finance.tools.market_data import MarketDataTool
from auto_finance.tools.news_data import NewsDataTool
from auto_finance.llm.google_adapter import GoogleGenerativeAIAdapter

class Container(containers.DeclarativeContainer):
    """Dependency Injection Container"""
    
    config = providers.Configuration()
    
    # Load configuration
    config.from_dict(load_config())

    # Configure Google LLM adapter
    google_llm = providers.Singleton(
        GoogleGenerativeAIAdapter,
        google_api_key=config.google_api_key,
    )
    
    # Tools with Alpha Vantage API key
    market_data_tool = providers.Singleton(
        MarketDataTool,
        alpha_vantage_key=config.alpha_vantage_key
    )
    
    news_data_tool = providers.Singleton(
        NewsDataTool,
        api_key=config.alpha_vantage_key
    )
    
    # Agents with their dependencies
    stock_analysis_agent = providers.Singleton(
        StockAnalysisAgent,
        llm_adapter=google_llm,
        market_tool=market_data_tool,
        news_tool=news_data_tool
    )