# auto_finance/actions/analyze_stock.py

from typing import List
from auto_finance.config.di import Container
from auto_finance.config.settings import load_config
from auto_finance.agents.types import AnalysisRequest, AgentResponse
from auto_finance.utils.cache import CacheManager
import logging
from datetime import datetime
import csv
import os
from pathlib import Path

logger = logging.getLogger(__name__)

class StockAnalysisCache:
    """Cache manager for stock analysis results"""
    def __init__(self):
        self.cache = CacheManager("stock_analysis")
    
    def get(self, ticker: str) -> AgentResponse:
        """Get cached analysis result"""
        return self.cache.get(
            ticker,
            deserializer=AgentResponse.from_dict
        )
    
    def set(self, ticker: str, result: AgentResponse):
        """Cache analysis result"""
        self.cache.set(ticker, result.to_dict())

def analyze_stocks(tickers: List[str], container: Container) -> List[AgentResponse]:
    """
    Analyze multiple stocks and return recommendations
    
    Args:
        tickers: List of stock ticker symbols
        container: DI container
        
    Returns:
        List of analysis results
    """
    logger.info(f"Starting analysis for tickers: {tickers}")
    agent = container.analysis_agent()
    results = []
    cache = StockAnalysisCache()
    
    for ticker in tickers:
        logger.info(f"Analyzing ticker: {ticker}")
        # Check cache first
        if cached_result := cache.get(ticker):
            logger.info(f"Using cached analysis for {ticker}")
            logger.info(f"cached_result: {cached_result}")
            results.append(cached_result)
            continue

        request = AnalysisRequest(
            symbol=ticker,
            include_technicals=True,
            include_fundamentals=True,
            include_news=True,
            timeframe="medium",
            risk_tolerance="moderate"
        )
        
        try:
            result = agent.run(request)
            logger.info(f"Analysis completed for {ticker}")
            logger.info(f"Analysis result: {result}")
            # Cache the result 
            if result.success:
                cache.set(ticker, result)
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to analyze {ticker}: {str(e)}", exc_info=True)
            results.append(AgentResponse(
                ticker=ticker,
                success=False,
                message=f"Analysis failed for {ticker}",
                error=str(e)
            ))
    
    return results

def export_to_csv(results: List[AgentResponse], output_file: str):
    """
    Export analysis results to CSV file
    
    Args:
        results: List of analysis results
        output_file: Path to output CSV file
    """
    # Create output directory if it doesn't exist
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    
    rows = []
    for result in results:
        if result.success:
            analysis = result.data
            row = {
                'Ticker': result.ticker,
                'Recommendation': analysis['recommendation'],
                'Confidence Level': analysis['confidence_level'],
                'Short Term Target': analysis['price_targets']['short_term'],
                'Medium Term Target': analysis['price_targets']['medium_term'],
                'Long Term Target': analysis['price_targets']['long_term'],
                'Technical Trend': analysis['technical_analysis']['trend'],
                'Fundamental Rating': analysis['fundamental_analysis']['valuation'],
                'News Sentiment': analysis['news_analysis']['overall_sentiment'],
                'Analysis Date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'Summary': analysis['summary']
            }
            rows.append(row)
        else:
            rows.append({
                'Ticker': result.ticker,  # Extract ticker from error message
                'Recommendation': 'ERROR',
                'Confidence Level': 0.0,
                'Short Term Target': 'N/A',
                'Medium Term Target': 'N/A',
                'Long Term Target': 'N/A',
                'Technical Trend': 'N/A',
                'Fundamental Rating': 'N/A',
                'News Sentiment': 'N/A',
                'Analysis Date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'Summary': 'N/A',
            })
    
    # Sort by confidence level and recommendation
    sorted_rows = sorted(rows, 
                        key=lambda x: (float(x['Confidence Level']) if x['Confidence Level'] != 'N/A' else 0.0, 
                                     x['Recommendation']), 
                        reverse=True)
    
    if rows:
        try:
            with open(output_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(sorted_rows)
            logger.info(f"Analysis results exported to: {output_path}")
        except Exception as e:
            logger.error(f"Failed to write CSV file: {str(e)}")
            raise

def handle(args, cwd):
    """Handle the analyze_stock command"""
    logger.info("Starting stock analysis command")
    try:
        # Load configuration
        logger.debug("Loading configuration")
        config = load_config()
        
        # Initialize container
        logger.debug("Initializing DI container")
        container = Container()
        container.config.from_dict(config)
        
        # Parse tickers
        tickers = [t.strip() for t in args.stock_ticker.split(',')]
        logger.info(f"Analyzing tickers: {tickers}")
        
        # Run analysis
        results = analyze_stocks(tickers, container)
        
        # Export to CSV
        output_file = args.output_csv if hasattr(args, 'output_csv') else \
            os.path.join(cwd, f"stock_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        export_to_csv(results, output_file)
        print(f"\nAnalysis results exported to: {output_file}")
        
        # Print results to console
        for result in results:
            if result.success:
                analysis = result.data
                print(f"\nAnalysis Results for {result.ticker}:")
                print("=" * 50)
                print(f"Recommendation: {analysis['recommendation']}")
                print(f"Confidence Level: {analysis['confidence_level']:.2f}")
                print(f"\nSummary: {analysis['summary']}")
            else:
                print(f"\nError analyzing stock: {result.error}")
                print("=" * 50)
                        
    except Exception as e:
        logger.error(f"Command failed: {str(e)}", exc_info=True)
        print(f"Error: {str(e)}")
        print("\nPlease make sure:")
        print("1. You have created a .env file with your API keys")
        print("2. The API keys are valid")
        print("3. The environment variables are properly loaded")

def setup(subparsers):
    """Setup the command line parser"""
    analyze_stock_parser = subparsers.add_parser(
        "analyze_stock",
        help="Analyse one or more stocks"
    )

    analyze_stock_parser.add_argument(
        "--stock-ticker",
        required=True,
        help="Comma-separated list of stock tickers to analyze"
    )
    
    analyze_stock_parser.add_argument(
        "--output-csv",
        required=False,
        default="AutoFinance/auto-finance/build/output.csv",
        help="Path to output CSV file (optional)"
    )
    
    return analyze_stock_parser