# AutoFinance - Quick Start Guide

This guide will help you get AutoFinance up and running in under 10 minutes.

## Prerequisites

- Python 3.9 or higher
- Internet connection (for installing dependencies and fetching market data)
- Terminal/Command line access

## Step 1: Install UV Package Manager

UV is a fast, modern Python package manager. Install it with:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

After installation, restart your terminal or run:

```bash
source $HOME/.local/bin/env
```

Verify installation:

```bash
uv --version
```

## Step 2: Get API Keys

AutoFinance requires two API keys to function:

### Google Gemini API Key (Required)

Google Gemini powers the AI analysis engine.

1. Visit [Google AI Studio](https://ai.google.dev/)
2. Click **"Get API key"** in the top right
3. If you don't have a project:
   - Click **"Create API key in new project"**
   - Wait for the project to be created
4. Copy your API key (starts with `AI...`)

**Note**: Google AI Studio offers a generous free tier with:
- 15 requests per minute
- 1 million tokens per minute
- 1,500 requests per day

### Finnhub API Key (Required)

Finnhub provides real-time market data and news.

1. Visit [Finnhub.io](https://finnhub.io/)
2. Click **"Get free API key"** or **"Sign Up"**
3. Create an account (email verification required)
4. Once logged in, find your API key on the dashboard
5. Copy your API key

**Note**: Free tier includes:
- 60 API calls per minute
- Real-time stock prices
- Company news
- Basic financials

## Step 3: Configure Environment Variables

Create a `.env` file in the project root directory:

```bash
cd /path/to/auto-finance
touch .env
```

Open `.env` in your favorite text editor and add:

```env
# Required API Keys
GOOGLE_API_KEY=your_google_api_key_here
FINNHUB_KEY=your_finnhub_api_key_here

# Optional Configuration
GOOGLE_MODEL_NAME=gemini-2.5-pro
GOOGLE_TEMPERATURE=0.3
LOG_LEVEL=INFO
```

Replace `your_google_api_key_here` and `your_finnhub_api_key_here` with your actual API keys.

**Example `.env` file:**

```env
GOOGLE_API_KEY=AIzaSyDxxxxxxxxxxxxxxxxxxxxxxxxxxx
FINNHUB_KEY=ct1234567890abcdef
GOOGLE_MODEL_NAME=gemini-2.5-pro
GOOGLE_TEMPERATURE=0.3
LOG_LEVEL=INFO
```

**Configuration Options:**

- `GOOGLE_MODEL_NAME`: Choose between:
  - `gemini-2.5-pro` (recommended - best quality)
  - `gemini-1.5-flash` (faster, good for development)
- `GOOGLE_TEMPERATURE`: Controls randomness (0.0-1.0)
  - Lower = more focused/deterministic
  - Higher = more creative/varied
- `LOG_LEVEL`: Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`)

## Step 4: Install Dependencies

From the project root directory:

```bash
uv sync
```

This will:
- Create a virtual environment in `.venv/`
- Install all required dependencies
- Lock dependencies in `uv.lock`

**Expected output:**
```
Resolved 198 packages in 5.95s
...
Installed 87 packages
```

## Step 5: Run Your First Analysis

Now you're ready to analyze stocks!

### Option A: CLI Analysis (Quick)

Analyze a single stock:

```bash
uv run python3 -m auto_finance.cli analyze_stock --stock-ticker AAPL
```

Analyze multiple stocks:

```bash
uv run python3 -m auto_finance.cli analyze_stock --stock-ticker "AAPL,MSFT,NVDA"
```

Save results to CSV:

```bash
uv run python3 -m auto_finance.cli analyze_stock --stock-ticker "AAPL,MSFT,NVDA" --output "results.csv"
```

### Option B: Web Interface (Recommended for Beginners)

Start the web server:

```bash
uv run auto_finance_web
```

You should see:

```
INFO:     Started server process
INFO:     Uvicorn running on http://127.0.0.1:8000
```

Open your browser and navigate to:

```
http://127.0.0.1:8000
```

The web interface provides:
- **Stock Analysis**: Enter one or more ticker symbols (e.g., `AAPL, MSFT, TSLA`)
- **Portfolio Management**: Upload a CSV file with your portfolio
- **Progress Tracking**: Real-time updates for long-running analyses
- **Export Results**: Download analysis results as CSV

## Step 6: Try Portfolio Analysis

### Create a Sample Portfolio CSV

Create a file named `my_portfolio.csv`:

```csv
symbol,shares,average_cost,purchase_date
AAPL,100,150.00,2024-01-15
MSFT,50,350.00,2024-02-01
NVDA,25,400.00,2024-03-10
TSLA,30,200.00,2024-01-20
```

**CSV Format:**
- `symbol`: Stock ticker (e.g., AAPL, MSFT)
- `shares`: Number of shares you own
- `average_cost`: Average price per share you paid
- `purchase_date`: When you bought (YYYY-MM-DD format)

### Analyze Your Portfolio

**Using CLI:**

```bash
uv run python3 -m auto_finance.cli manage_portfolio --portfolio-csv "my_portfolio.csv" --output "portfolio_analysis.csv"
```

**Using Web Interface:**

1. Go to http://127.0.0.1:8000
2. Click on the **Portfolio Management** section
3. Upload your `my_portfolio.csv` file
4. Wait for analysis to complete (progress bar will show status)
5. View recommendations and insights

## Understanding the Output

### Stock Analysis Output

Each stock analysis includes:

- **Recommendation**: BUY, SELL, or HOLD
- **Confidence Level**: How confident the AI is (0-1)
- **Price Targets**: Short-term, medium-term, and long-term price predictions
- **Technical Analysis**: Trend, support/resistance levels, momentum indicators
- **Fundamental Analysis**: Valuation, growth potential, financial health
- **News Sentiment**: Overall market perception based on recent news
- **Risk Factors**: Key risks to consider
- **Opportunities**: Potential catalysts and growth drivers

### Portfolio Analysis Output

Portfolio analysis provides:

- **Portfolio Metrics**: Total value, gain/loss, risk score, volatility
- **Sector Allocation**: How your portfolio is distributed across sectors
- **Recommendations**: Specific buy/sell actions to optimize your portfolio
- **Risk Management**: Advice on managing portfolio risk
- **Tax Implications**: Considerations for tax-efficient trading
- **Strategy**: Overall strategic recommendations

## Caching

Results are automatically cached in `.cache/` directory for 24 hours. This means:

- Faster subsequent analyses of the same stocks
- Reduced API calls (saves your quota)
- Offline access to recent analyses

To clear the cache:

```bash
rm -rf .cache/
```

## Common Issues and Solutions

### Issue: "Missing required environment variables"

**Solution**: Make sure your `.env` file exists and contains both API keys:

```bash
cat .env
```

### Issue: "API key invalid" or "401 Unauthorized"

**Solution**:
- Verify your API keys are correct (no extra spaces)
- For Google: Make sure you copied the full key (starts with `AI...`)
- For Finnhub: Try regenerating the key from the dashboard

### Issue: "Rate limit exceeded"

**Solution**:
- Free tier has limits (15 req/min for Google, 60 req/min for Finnhub)
- Wait a few minutes before retrying
- Analysis results are cached, so re-running won't hit the API again

### Issue: Module import errors

**Solution**: Make sure you're using `uv run` to execute commands:

```bash
uv run python3 -m auto_finance.cli analyze_stock --stock-ticker AAPL
```

## Next Steps

- **Explore the Web Interface**: Try analyzing different stocks and portfolios
- **Read the README.md**: Learn about the architecture and advanced features
- **Customize Settings**: Adjust temperature, model, and logging in `.env`
- **Schedule Regular Analysis**: Set up cron jobs to analyze your portfolio daily
- **Integrate with Your Workflow**: Use the API programmatically in your own scripts

## Getting Help

If you encounter issues:

1. Check the logs (set `LOG_LEVEL=DEBUG` in `.env`)
2. Verify your API keys are valid and have quota remaining
3. Make sure you're using Python 3.9 or higher
4. Check that all dependencies are installed (`uv sync`)

## Example Session

Here's a complete example from start to finish:

```bash
# 1. Install UV
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# 2. Navigate to project
cd /path/to/auto-finance

# 3. Create .env file
echo "GOOGLE_API_KEY=AIzaSy..." > .env
echo "FINNHUB_KEY=ct..." >> .env

# 4. Install dependencies
uv sync

# 5. Run analysis
uv run python3 -m auto_finance.cli analyze_stock --stock-ticker "AAPL,NVDA"

# 6. Start web interface
uv run auto_finance_web
```

**Congratulations!** You're now ready to use AutoFinance for AI-powered stock analysis and portfolio management.
