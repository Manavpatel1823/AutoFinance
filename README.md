# AutoFinance

# Setup
* poetry install
* python3 -m auto_finance.cli analyze_stock --stock-ticker NVDA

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
