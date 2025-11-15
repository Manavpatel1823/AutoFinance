from dependency_injector import containers, providers
from auto_finance.config.settings import load_config
from auto_finance.agents.analysis_agent import StockAnalysisAgent
from auto_finance.agents.portfolio_agent import PortfolioAgent
from auto_finance.agents.critique_agent import CritiqueAgent
from auto_finance.tools.market_data import MarketDataTool
from auto_finance.tools.news_data import NewsDataTool
from auto_finance.llm.google_adapter import GoogleGenerativeAIAdapter
from auto_finance.llm.openai_adapter import OpenAIAdapter
import finnhub

class Container(containers.DeclarativeContainer):
    """Dependency Injection Container"""
    
    config = providers.Configuration()
    
    # Load configuration
    config.from_dict(load_config())

    # Configure Google LLM adapter
    llm_adapter = providers.Singleton(
        GoogleGenerativeAIAdapter,
        google_api_key=config.google_api_key,
        model_name=config.google_model_name,
        temperature=config.google_temperature,
    )
    
    # Initialize Finnhub client
    finnhub_client = providers.Singleton(
        finnhub.Client,
        api_key=config.finnhub_key
    )
    
    # Market data tool with Finnhub
    market_tool = providers.Singleton(
        MarketDataTool,
        finnhub_client=finnhub_client
    )
    
    # News data tool with Finnhub
    news_tool = providers.Singleton(
        NewsDataTool,
        finnhub_client=finnhub_client
    )
    
    # Stock analysis agent with its dependencies
    analysis_agent = providers.Singleton(
        StockAnalysisAgent,
        llm_adapter=llm_adapter,
        market_tool=market_tool,
        news_tool=news_tool
    )

    # Portfolio agent with its dependencies
    portfolio_agent = providers.Singleton(
        PortfolioAgent,
        llm_adapter=llm_adapter,
        market_tool=market_tool,
        news_tool=news_tool,
        analysis_agent=analysis_agent
    )

    # Critique agent with its dependencies
    critique_agent = providers.Singleton(
        CritiqueAgent,
        llm_adapter=llm_adapter
    )

def create_container():
    """Create and return configured container"""
    container = Container()
    container.init_resources()
    return container
