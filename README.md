# AutoFinance

An AI-powered portfolio management and stock analysis platform leveraging Google Gemini, LangGraph agents, and real-time market data to provide intelligent investment insights.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![UV](https://img.shields.io/badge/uv-package%20manager-purple)](https://github.com/astral-sh/uv)

## Overview

AutoFinance combines advanced AI models with real-time financial data to deliver comprehensive stock analysis and portfolio optimization. The platform uses an agent-based architecture powered by LangGraph, enabling sophisticated multi-step reasoning and decision-making processes.

**Key Capabilities:**
- 🤖 AI-driven stock analysis with technical, fundamental, and sentiment analysis
- 📊 Portfolio optimization with risk metrics and rebalancing recommendations
- 📰 Real-time news sentiment analysis
- 💹 Technical indicators (RSI, MACD, Bollinger Bands, Moving Averages)
- 🎯 Price target predictions (short, medium, long-term)
- 🌐 Web interface and CLI access
- ⚡ Intelligent caching for performance and quota management

## Table of Contents

- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [API Keys](#api-keys)
- [Development](#development)
- [Contributing](#contributing)

## Quick Start

**New to AutoFinance?** See [QUICKSTART.md](QUICKSTART.md) for a detailed step-by-step guide.

```bash
# 1. Install UV
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# 2. Install dependencies
uv sync

# 3. Configure API keys (see Configuration section)
cp .env.example .env  # Edit with your API keys

# 4. Run analysis
uv run python3 -m auto_finance.cli analyze_stock --stock-ticker AAPL

# 5. Or start web interface
uv run auto_finance_web
# Navigate to http://127.0.0.1:8000
```

## Architecture

AutoFinance uses a modular, agent-based architecture built on these core principles:

### System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      User Interface                         │
│                 (CLI / Web Interface)                       │
└───────────────────────┬─────────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────────┐
│                  Action Layer                               │
│            (analyze_stock, manage_portfolio)                │
└───────────────────────┬─────────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────────┐
│                    Agent Layer                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   Analysis   │  │  Portfolio   │  │   Critique   │     │
│  │    Agent     │  │    Agent     │  │    Agent     │     │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘     │
│         │                  │                  │             │
└─────────┼──────────────────┼──────────────────┼─────────────┘
          │                  │                  │
┌─────────▼──────────────────▼──────────────────▼─────────────┐
│                     Tool Layer                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │  Market Data │  │  News Data   │  │  Technical   │     │
│  │     Tool     │  │     Tool     │  │  Indicators  │     │
│  └──────┬───────┘  └──────┬───────┘  └──────────────┘     │
└─────────┼──────────────────┼──────────────────────────────┘
          │                  │
┌─────────▼──────────────────▼──────────────────────────────┐
│               External Data Sources                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │ Yahoo Finance│  │   Finnhub    │  │ Google Gemini│   │
│  │   (yfinance) │  │   (News/Data)│  │     (LLM)    │   │
│  └──────────────┘  └──────────────┘  └──────────────┘   │
└──────────────────────────────────────────────────────────┘
```

### Core Components

#### 1. **Agent Layer** (Brain)

Intelligent agents that perform complex reasoning and decision-making:

- **StockAnalysisAgent** (`auto_finance/agents/analysis_agent.py`)
  - Orchestrates comprehensive stock analysis
  - Combines technical, fundamental, and sentiment analysis
  - Generates AI-powered recommendations with confidence scores
  - Implements caching for performance optimization

- **PortfolioAgent** (`auto_finance/agents/portfolio_agent.py`)
  - Analyzes entire portfolios holistically
  - Calculates risk metrics (Sharpe ratio, beta, max drawdown, VaR)
  - Generates rebalancing recommendations
  - Optimizes sector allocation and diversification

- **CritiqueAgent** (`auto_finance/agents/critique_agent.py`)
  - Validates and critiques analysis outputs
  - Ensures consistency and quality of recommendations

#### 2. **Tool Layer** (Sensors)

Specialized tools for data gathering and processing:

- **MarketDataTool** (`auto_finance/tools/market_data.py`)
  - Fetches real-time stock prices via Yahoo Finance
  - Retrieves fundamental metrics (P/E, market cap, revenue, margins)
  - Calculates technical indicators (RSI, MACD, Bollinger Bands)
  - Provides historical price data

- **NewsDataTool** (`auto_finance/tools/news_data.py`)
  - Retrieves company news from Finnhub API
  - Filters and ranks news by relevance and sentiment
  - Provides news summaries with timestamps

- **TechnicalIndicators** (`auto_finance/tools/technical_indicators.py`)
  - Computes RSI, MACD, moving averages, Bollinger Bands
  - Provides trend analysis and momentum indicators

#### 3. **LLM Adapters** (AI Interface)

Abstraction layer for different LLM providers:

- **GoogleGenerativeAIAdapter** (`auto_finance/llm/google_adapter.py`)
  - Primary adapter for Google Gemini models
  - Handles prompt engineering and response parsing

- **OpenAIAdapter** (`auto_finance/llm/openai_adapter.py`)
  - Alternative adapter for OpenAI GPT models

- **AnthropicAdapter** (`auto_finance/llm/anthropic_adapter.py`)
  - Alternative adapter for Claude models

#### 4. **Dependency Injection** (Wiring)

- **Container** (`auto_finance/config/di.py`)
  - Manages component lifecycle and dependencies
  - Configures and initializes all services
  - Enables testability and modularity

#### 5. **Caching System** (Performance)

- **CacheManager** (`auto_finance/utils/cache.py`)
  - Two-tier caching: memory (15 min) + disk (24 hours)
  - Namespace-based organization (news, market_data, stock_analysis)
  - Automatic expiration and invalidation
  - Reduces API calls and improves response time

#### 6. **Web Interface** (User Experience)

- **FastAPI Application** (`auto_finance/webapp/app.py`)
  - RESTful API endpoints for stock and portfolio analysis
  - Async job processing for long-running tasks
  - Progress tracking with real-time updates
  - Jinja2 templates for HTML rendering

## Features

### Stock Analysis

For each stock, AutoFinance provides:

1. **Technical Analysis**
   - Trend identification (bullish/bearish/neutral)
   - Support and resistance levels
   - Momentum indicators (RSI, MACD)
   - Volume analysis
   - Moving average crossovers

2. **Fundamental Analysis**
   - Valuation metrics (P/E ratio, P/B ratio)
   - Growth potential assessment
   - Financial health indicators
   - Competitive position analysis
   - Industry outlook

3. **News Sentiment Analysis**
   - Real-time news aggregation
   - Sentiment scoring (positive/negative/neutral)
   - Key developments and catalysts
   - Market perception analysis

4. **AI Recommendations**
   - BUY/SELL/HOLD recommendation
   - Confidence level (0-1 scale)
   - Detailed reasoning and justification
   - Price targets (short/medium/long-term)
   - Risk factors and opportunities

### Portfolio Management

For portfolios, AutoFinance calculates:

1. **Portfolio Metrics**
   - Total value and cost basis
   - Absolute and percentage gain/loss
   - Risk score (0-100)
   - Volatility (annualized standard deviation)
   - Sharpe ratio (risk-adjusted returns)
   - Beta (market sensitivity)
   - Maximum drawdown
   - Value at Risk (VaR)

2. **Diversification Analysis**
   - Sector allocation and weights
   - Diversity score (Herfindahl-Hirschman Index)
   - Correlation matrix between holdings
   - Position concentration risk

3. **Optimization Recommendations**
   - Specific buy/sell actions with share counts
   - Rebalancing suggestions
   - Sector allocation optimization
   - Risk management advice
   - Tax implications and mitigation strategies

## Installation

### Prerequisites

- Python 3.9 or higher
- UV package manager

### Install UV

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

### Install Dependencies

```bash
cd auto-finance
uv sync
```

This creates a virtual environment in `.venv/` and installs all dependencies.

### Optional: Development Dependencies

```bash
uv sync --all-extras
```

This installs additional tools for development (pytest, black, mypy, etc.).

## Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# Required
GOOGLE_API_KEY=your_google_api_key_here
FINNHUB_KEY=your_finnhub_api_key_here

# Optional
GOOGLE_MODEL_NAME=gemini-2.5-pro
GOOGLE_TEMPERATURE=0.3
LOG_LEVEL=INFO
```

### Configuration Options

- `GOOGLE_API_KEY`: Your Google AI Studio API key (required)
- `FINNHUB_KEY`: Your Finnhub API key (required)
- `GOOGLE_MODEL_NAME`: Gemini model to use (default: `gemini-2.5-pro`)
  - Options: `gemini-2.5-pro`, `gemini-1.5-flash`
- `GOOGLE_TEMPERATURE`: LLM temperature 0-1 (default: `0.3`)
  - Lower = more deterministic, Higher = more creative
- `LOG_LEVEL`: Logging verbosity (default: `INFO`)
  - Options: `DEBUG`, `INFO`, `WARNING`, `ERROR`

## Usage

### Command Line Interface (CLI)

#### Analyze Single Stock

```bash
uv run python3 -m auto_finance.cli analyze_stock --stock-ticker AAPL
```

#### Analyze Multiple Stocks

```bash
uv run python3 -m auto_finance.cli analyze_stock --stock-ticker "AAPL,MSFT,NVDA,TSLA"
```

#### Save Results to CSV

```bash
uv run python3 -m auto_finance.cli analyze_stock \
  --stock-ticker "AAPL,MSFT,NVDA" \
  --output "analysis_results.csv"
```

#### Analyze Portfolio

Create a CSV file with your portfolio (e.g., `my_portfolio.csv`):

```csv
symbol,shares,average_cost,purchase_date
AAPL,100,150.00,2024-01-15
MSFT,50,350.00,2024-02-01
NVDA,25,400.00,2024-03-10
```

Run portfolio analysis:

```bash
uv run python3 -m auto_finance.cli manage_portfolio \
  --portfolio-csv "my_portfolio.csv" \
  --output "portfolio_analysis.csv"
```

### Web Interface

Start the web server:

```bash
uv run auto_finance_web
```

Navigate to http://127.0.0.1:8000

**Features:**
- Stock analysis form (single or multiple tickers)
- Portfolio upload (CSV file)
- Real-time progress tracking
- Results visualization
- CSV export

## Project Structure

```
auto-finance/
├── auto_finance/
│   ├── __init__.py
│   ├── cli.py                      # CLI entry point
│   │
│   ├── actions/                    # High-level actions
│   │   ├── analyze_stock.py        # Stock analysis action
│   │   └── manage_portfolio.py     # Portfolio management action
│   │
│   ├── agents/                     # AI agents
│   │   ├── analysis_agent.py       # Stock analysis agent
│   │   ├── portfolio_agent.py      # Portfolio management agent
│   │   ├── critique_agent.py       # Critique and validation agent
│   │   ├── base.py                 # Base agent class
│   │   └── types.py                # Agent type definitions
│   │
│   ├── tools/                      # Data tools
│   │   ├── market_data.py          # Market data fetching
│   │   ├── news_data.py            # News aggregation
│   │   └── technical_indicators.py # Technical analysis
│   │
│   ├── llm/                        # LLM adapters
│   │   ├── base.py                 # Base LLM interface
│   │   ├── google_adapter.py       # Google Gemini adapter
│   │   ├── openai_adapter.py       # OpenAI adapter
│   │   └── anthropic_adapter.py    # Anthropic adapter
│   │
│   ├── config/                     # Configuration
│   │   ├── settings.py             # Settings loader
│   │   └── di.py                   # Dependency injection
│   │
│   ├── models/                     # Data models
│   │   ├── data_models.py          # Core data models
│   │   └── responses.py            # Response models
│   │
│   ├── schemas/                    # Validation schemas
│   │   └── analysis_schema.py      # Analysis schemas
│   │
│   ├── prompts/                    # AI prompts
│   │   └── stock_analysis_prompt.py # Stock analysis prompts
│   │
│   ├── utils/                      # Utilities
│   │   └── cache.py                # Caching system
│   │
│   ├── webapp/                     # Web application
│   │   ├── app.py                  # FastAPI application
│   │   └── templates/              # HTML templates
│   │       ├── index.html
│   │       ├── stock_results.html
│   │       ├── portfolio_results.html
│   │       └── progress.html
│   │
│   └── exceptions.py               # Custom exceptions
│
├── .cache/                         # Cache directory (gitignored)
├── .env                            # Environment variables (gitignored)
├── pyproject.toml                  # Project metadata and dependencies
├── uv.lock                         # Locked dependencies
├── README.md                       # This file
├── QUICKSTART.md                   # Quick start guide
└── LICENSE                         # License file
```

## How It Works

### Stock Analysis Flow

```
1. User Input (Ticker Symbol)
        ↓
2. Action Layer (analyze_stock)
        ↓
3. Check Cache (CacheManager)
        ↓ (if miss)
4. StockAnalysisAgent.run()
        ↓
5. Gather Data
   ├── MarketDataTool → Yahoo Finance (price, fundamentals)
   └── NewsDataTool → Finnhub (company news)
        ↓
6. Prepare Prompt
   └── Format data for LLM consumption
        ↓
7. LLM Analysis (Google Gemini)
   └── Generate comprehensive analysis
        ↓
8. Parse & Validate Response
   └── Extract structured data
        ↓
9. Cache Result
   └── Store for 24 hours
        ↓
10. Return to User
    └── JSON/CSV/HTML format
```

### Portfolio Analysis Flow

```
1. User Input (Portfolio CSV)
        ↓
2. Action Layer (manage_portfolio)
        ↓
3. Parse Portfolio
   └── Convert CSV to Portfolio object
        ↓
4. PortfolioAgent.run()
        ↓
5. Analyze Each Position
   ├── For each stock:
   │   ├── Check cache
   │   └── Run StockAnalysisAgent
   └── Aggregate results
        ↓
6. Calculate Portfolio Metrics
   ├── Risk metrics (volatility, Sharpe, beta)
   ├── Sector allocation
   └── Correlation analysis
        ↓
7. Prepare Portfolio Prompt
   └── Format metrics and analyses for LLM
        ↓
8. LLM Portfolio Optimization
   └── Generate rebalancing recommendations
        ↓
9. Parse Recommendations
   └── Extract buy/sell actions
        ↓
10. Return to User
    └── Detailed portfolio analysis + recommendations
```

### Caching Strategy

AutoFinance uses intelligent two-tier caching:

**Memory Cache (Tier 1):**
- TTL: 15 minutes
- Fast access for repeated requests
- Cleared on application restart

**Disk Cache (Tier 2):**
- TTL: 24 hours
- Persistent across restarts
- Namespace-based organization
- Location: `.cache/`

**Benefits:**
- Reduces API calls (saves quota and costs)
- Faster response times
- Offline analysis of cached stocks
- Graceful degradation when APIs are down

## API Keys

### Google Gemini API

**Get your key:**
1. Visit [Google AI Studio](https://ai.google.dev/)
2. Create or select a project
3. Generate an API key

**Free Tier Limits:**
- 15 requests per minute
- 1 million tokens per minute
- 1,500 requests per day

### Finnhub API

**Get your key:**
1. Visit [Finnhub.io](https://finnhub.io/)
2. Sign up for a free account
3. Copy your API key from the dashboard

**Free Tier Limits:**
- 60 API calls per minute
- Real-time data for US stocks
- Company news and basic financials

## Development

### Running Tests

```bash
uv run pytest
```

### Code Formatting

```bash
# Format with Black
uv run black auto_finance/

# Sort imports
uv run isort auto_finance/
```

### Type Checking

```bash
uv run mypy auto_finance/
```

### Linting

```bash
uv run flake8 auto_finance/
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Acknowledgments

- **Google Gemini** for AI-powered analysis
- **Finnhub** for market data and news
- **Yahoo Finance** (yfinance) for historical data
- **LangGraph** for agent orchestration
- **FastAPI** for web framework
- **UV** for fast package management

---

**Need help getting started?** Check out [QUICKSTART.md](QUICKSTART.md) for a detailed walkthrough.
