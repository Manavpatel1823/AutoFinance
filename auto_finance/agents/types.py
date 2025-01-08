from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, validator
import json
import re
import logging
import pandas as pd

logger = logging.getLogger(__name__)

def clean_numeric_string(value: str) -> float:
    """Clean string containing currency symbols and commas"""
    if isinstance(value, (int, float)):
        return float(value)
    # Remove currency symbols, commas, and whitespace
    cleaned = re.sub(r'[,$\s]', '', str(value))
    # Handle percentages
    if '%' in cleaned:
        cleaned = cleaned.replace('%', '')
        return float(cleaned) / 100
    return float(cleaned)

class AgentResponse(BaseModel):
    """Response from an agent"""
    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    ticker: Optional[str] = "PORTFOLIO"  # Default to PORTFOLIO for portfolio-level responses

    @classmethod
    def from_error(cls, error: str, ticker: str = "PORTFOLIO") -> 'AgentResponse':
        """Create an error response"""
        return cls(
            success=False,
            message=f"Error: {error}",
            error=error,
            ticker=ticker
        )

    @classmethod
    def from_success(cls, data: Dict[str, Any], message: str, ticker: str = "PORTFOLIO") -> 'AgentResponse':
        """Create a success response"""
        return cls(
            success=True,
            message=message,
            data=data,
            ticker=ticker
        )

    def to_dict(self) -> dict:
        """Convert response to dictionary"""
        return self.model_dump()

    @classmethod
    def from_dict(cls, data: dict) -> 'AgentResponse':
        """Create response from dictionary"""
        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return self.model_dump()

class Position(BaseModel):
    """Model representing a portfolio position"""
    symbol: str
    shares: float
    average_cost: float
    current_price: float = 0.0
    current_value: float = 0.0
    profit_loss: float = 0.0
    profit_loss_percent: float = 0.0
    weight: float = 0.0
    last_updated: datetime = Field(default_factory=datetime.now)
    
    @classmethod
    def from_dataframe_row(cls, row: pd.Series, market_data: Dict[str, Any]) -> 'Position':
        """Create Position from DataFrame row with market data"""
        symbol = row['Ticker']
        
        # Use 'Last Price' from CSV or fallback to market data
        current_price = clean_numeric_string(row['Last Price'])
        if current_price == 0.0:
            current_price = (
                market_data.get(symbol, {})
                .get('market_data', {})
                .get('current_price', 0.0)
            )
        
        logger.debug(f"Processing position for {symbol} with price {current_price}")
        
        return cls(
            symbol=symbol,
            shares=clean_numeric_string(row['Shares']),
            average_cost=clean_numeric_string(row['Average Cost Basis']),
            current_price=float(current_price),
            weight=clean_numeric_string(row['Percent Of Account']) / 100
        )

class PortfolioMetrics(BaseModel):
    """Model for portfolio performance metrics"""
    total_value: float
    cash_balance: float = 0.0  # Default to 0 if not provided
    invested_value: float
    total_profit_loss: float
    total_profit_loss_percent: float
    sharpe_ratio: Optional[float] = None
    beta: Optional[float] = None
    alpha: Optional[float] = None
    diversity_score: float = 0.0  # Default to 0 if not calculated yet

class PortfolioRecommendation(BaseModel):
    """Model for portfolio recommendations"""
    action: str  # "BUY", "SELL", "REBALANCE"
    symbol: Optional[str] = None
    shares: Optional[int] = None
    reason: str
    priority: int  # 1-5, where 1 is highest priority
    expected_impact: str

class Portfolio(BaseModel):
    """Model representing the complete portfolio"""
    positions: List[Position]
    metrics: PortfolioMetrics = PortfolioMetrics(
        total_value=0.0,
        cash_balance=0.0,
        invested_value=0.0,
        total_profit_loss=0.0,
        total_profit_loss_percent=0.0,
        diversity_score=0.0
    )
    risk_tolerance: str = "moderate"
    investment_horizon: str = "long_term"
    target_allocations: Optional[Dict[str, float]] = None

    @classmethod
    def from_dataframe(cls, df):
        """Create Portfolio instance from DataFrame"""
        logger.info("Starting portfolio creation from DataFrame")
        positions = []
        total_value = 0.0
        
        try:
            # Map CSV columns to Position fields
            for idx, row in df.iterrows():
                logger.debug(f"Processing row {idx} for symbol {row['Ticker']}")
                try:
                    position = Position(
                        symbol=row['Ticker'],
                        shares=clean_numeric_string(row['Quantity']),
                        average_cost=clean_numeric_string(row['Average Cost Basis']),
                        current_price=clean_numeric_string(row['Last Price']),
                        current_value=clean_numeric_string(row['Current Value']),
                        weight=clean_numeric_string(row['Percent Of Account']) / 100,
                        profit_loss=clean_numeric_string(row['Total Gain/Loss Dollar']),
                        profit_loss_percent=clean_numeric_string(row['Total Gain/Loss Percent']),
                        last_updated=datetime.now()
                    )
                    positions.append(position)
                    total_value += position.current_value
                    logger.debug(f"Successfully processed position for {row['Ticker']}")
                except Exception as e:
                    logger.error(f"Error processing position for {row['Ticker']}: {str(e)}")
                    raise

            logger.info(f"Processed {len(positions)} positions")

            # Calculate portfolio metrics
            total_cost_basis = sum(clean_numeric_string(row['Cost Basis Total']) for _, row in df.iterrows())
            total_profit_loss = sum(clean_numeric_string(row['Total Gain/Loss Dollar']) for _, row in df.iterrows())
            
            # Calculate diversity score based on position weights
            weights = [clean_numeric_string(row['Percent Of Account']) / 100 for _, row in df.iterrows()]
            diversity_score = 1 - sum(w * w for w in weights)

            logger.debug(f"Portfolio metrics calculated: Total Value={total_value}, Cost Basis={total_cost_basis}")

            metrics = PortfolioMetrics(
                total_value=total_value,
                cash_balance=0.0,
                invested_value=total_cost_basis,
                total_profit_loss=total_profit_loss,
                total_profit_loss_percent=(
                    (total_profit_loss / total_cost_basis * 100)
                    if total_cost_basis > 0 else 0.0
                ),
                diversity_score=diversity_score
            )
            
            # Create portfolio with calculated metrics
            portfolio = cls(
                positions=positions,
                metrics=metrics
            )
            
            logger.info("Successfully created portfolio from DataFrame")
            return portfolio

        except Exception as e:
            logger.error(f"Error creating portfolio from DataFrame: {str(e)}", exc_info=True)
            raise

class AnalysisRequest(BaseModel):
    """Request for stock analysis"""
    symbol: str
    include_technicals: bool = True
    include_fundamentals: bool = True
    include_news: bool = True
    timeframe: str = "medium"  # short, medium, long
    risk_tolerance: str = "moderate"  # conservative, moderate, aggressive

class AnalysisMetrics(BaseModel):
    """Model for analysis metrics"""
    technical_score: float = Field(ge=0, le=10)
    fundamental_score: float = Field(ge=0, le=10)
    sentiment_score: float = Field(ge=0, le=10)
    overall_score: float = Field(ge=0, le=10)
    confidence_level: float = Field(ge=0, le=1)

class TechnicalAnalysis(BaseModel):
    trend: str = Field(..., pattern="^(bullish|bearish|neutral|sideways)$")
    support_levels: List[float] = Field(..., min_items=2, max_items=3)
    resistance_levels: List[float] = Field(..., min_items=2, max_items=3)
    momentum: str
    volume_analysis: str

class FundamentalAnalysis(BaseModel):
    valuation: str
    growth_potential: str
    financial_health: str
    competitive_position: str
    industry_outlook: str

class NewsAnalysis(BaseModel):
    overall_sentiment: str
    key_developments: List[str] = Field(default_factory=list)
    market_perception: str

class PriceTargets(BaseModel):
    short_term: float
    medium_term: float
    long_term: float

class StockAnalysis(BaseModel):
    recommendation: str
    confidence_level: float
    summary: str
    technical_analysis: dict
    fundamental_analysis: dict
    news_analysis: NewsAnalysis
    risk_factors: List[str]
    opportunities: List[str]
    price_targets: dict

    @classmethod
    def parse_raw(cls, content: str):
        try:
            data = content
            if isinstance(content, str):
                # Remove markdown code block formatting
                content = content.strip()
                if content.startswith("```json"):
                    content = content[7:]  # Remove ```json
                elif content.startswith("```"):
                    content = content[3:]  # Remove ```
                if content.endswith("```"):
                    content = content[:-3]  # Remove trailing ```
                content = content.strip()
                
                data = json.loads(content)  # Parse the cleaned JSON string
                
            logger.debug(f"Parsing data for StockAnalysis: {data}")
            return cls(**data)
        except Exception as e:
            logger.error(f"Failed to parse analysis response: {str(e)}")
            raise ValueError(f"Failed to parse analysis response: {str(e)}")