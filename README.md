# AutoFinance

# Setup
* poetry install
* python3 -m auto_finance.cli analyze_stock --stock-ticker NVDA
* python3 -m auto_finance.cli analyze_stock --stock-ticker "ADBE" --output "build/analysis_results.csv" > build/output.log 2>&1
* python3 -m auto_finance.cli manage_portfolio --portfolio-csv "build/test_portfolio.csv" --output "build/analysis_results.csv" > build/output_1.log 2>&1
* run auto_finance_web, Open http://127.0.0.1:8000

## Features

- Comprehensive stock analysis using multiple data sources
- Technical and fundamental analysis
- News sentiment analysis
- AI-powered recommendations
- Portfolio optimization suggestions

## Configuration

The following environment variables are required:

- `GOOGLE_API_KEY`: Your Google API key for the LLM
- `ALPHA_VANTAGE_KEY`: Your Alpha Vantage API key for market data

Optional configuration:
- `LOG_LEVEL`: Logging level (default: INFO)
