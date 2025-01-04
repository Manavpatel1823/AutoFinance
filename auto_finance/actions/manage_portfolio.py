
import logging
import os
import pandas as pd

from auto_finance.config.di import Container
from auto_finance.config.settings import load_config
from auto_finance.agents.types import AgentResponse, Portfolio

logger = logging.getLogger(__name__)

def analyze_portfolio(portfolio_csv: str, container: Container) -> AgentResponse:
    """Analyze portfolio and generate recommendations"""
    logger.info(f"Starting portfolio analysis for: {portfolio_csv}")
    
    try:
        # Initialize portfolio agent
        portfolio_agent = container.portfolio_agent()
        
        # Load portfolio from CSV
        portfolio = Portfolio.from_dataframe(pd.read_csv(portfolio_csv))
        logger.info(f"Loaded portfolio with {len(portfolio.positions)} positions")

        # Run portfolio analysis
        result = portfolio_agent.run(portfolio=portfolio)
        
        if not result.success:
            return AgentResponse.from_error(
                error=result.error or "Unknown error in portfolio analysis",
                ticker="PORTFOLIO"
            )
            
        return result
        
    except Exception as e:
        logger.error(f"Portfolio analysis failed: {str(e)}", exc_info=True)
        return AgentResponse.from_error(str(e))

def export_to_csv(result: AgentResponse, output_path: str):
    """Export analysis results to CSV"""
    if not result.success or not result.data:
        logger.error("No valid data to export")
        return
    
    try:
        data = result.data
        portfolio_analysis = data.get('portfolio_analysis', {})
        
        # Prepare data for CSV
        rows = [
            # Portfolio Summary
            {
                'Section': 'Portfolio Summary',
                'Total Value': portfolio_analysis.get('metrics', {}).get('total_value', 'N/A'),
                'Risk Score': portfolio_analysis.get('metrics', {}).get('risk_score', 'N/A'),
                'Diversity Score': portfolio_analysis.get('metrics', {}).get('diversity_score', 'N/A')
            }
        ]
        
        # Add recommendations
        for rec in portfolio_analysis.get('recommendations', []):
            rows.append({
                'Section': 'Recommendation',
                'Symbol': rec.get('symbol', 'N/A'),
                'Action': rec.get('action', 'N/A'),
                'Shares': rec.get('shares', 'N/A'),
                'Reason': rec.get('reason', 'N/A')
            })
        
        # Add tax implications
        for tax_imp in portfolio_analysis.get('tax_implications', []):
            rows.append({
                'Section': 'Tax Implication',
                'Action': tax_imp.get('action', 'N/A'),
                'Impact': tax_imp.get('tax_impact', 'N/A'),
                'Mitigation': tax_imp.get('mitigation', 'N/A')
            })
        
        # Write to CSV
        pd.DataFrame(rows).to_csv(output_path, index=False)
        logger.info(f"Analysis results exported to: {output_path}")
        
    except Exception as e:
        logger.error(f"Error exporting results to CSV: {str(e)}", exc_info=True)
        raise

def handle(args, cwd):
    """Handle the manage_portfolio command"""
    logger.info("Starting portfolio management command")
    try:
        # Initialize container
        config = load_config()
        container = Container()
        container.config.from_dict(config)
        
        # Run analysis
        result = analyze_portfolio(args.portfolio_csv, container)
        if not result.success:
            print(f"\nPortfolio Analysis Error:\n{result.error}")
            return
            
        # Export results if successful
        output_file = args.output_csv or os.path.join(cwd, "build/analysis_results.csv")
        export_to_csv(result, output_file)
        
        # Print summary
        print("\nPortfolio Analysis Summary:")
        print("=" * 50)
        metrics = result.data.get('portfolio_analysis', {}).get('metrics', {})
        print(f"Total Value: ${metrics.get('total_value', 0):,.2f}")
        print(f"Risk Score: {metrics.get('risk_score', 0):.1f}/100")
        print(f"Diversity Score: {metrics.get('diversity_score', 0):.1f}/100")
        
        # Print recommendations
        print("\nKey Recommendations:")
        for rec in result.data.get('portfolio_analysis', {}).get('recommendations', [])[:3]:
            print(f"- {rec['action']} {rec['shares']} shares of {rec['symbol']}: {rec['reason']}")
                
    except Exception as e:
        logger.error(f"Command failed: {str(e)}", exc_info=True)
        print(f"\nError: {str(e)}")

def setup(subparsers):
    """Setup the command line parser"""
    parser = subparsers.add_parser(
        "manage_portfolio",
        help="Analyze and optimize investment portfolio"
    )
    
    parser.add_argument(
        "--portfolio-csv",
        required=True,
        help="Path to portfolio CSV file"
    )
    
    parser.add_argument(
        "--output-csv",
        required=False,
        help="Path to output CSV file (optional)"
    )
    
    return parser 