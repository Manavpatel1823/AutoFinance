from typing import Dict, List, Any, Optional, Callable
from datetime import datetime
import logging
from langchain_core.messages import HumanMessage
import pandas as pd
import json
import numpy as np

from auto_finance.agents.base import BaseAgent
from auto_finance.agents.analysis_agent import StockAnalysisAgent
from auto_finance.agents.types import AgentResponse, AnalysisRequest, Portfolio, PortfolioRecommendation
from auto_finance.tools.market_data import MarketDataTool
from auto_finance.tools.news_data import NewsDataTool
from auto_finance.llm.base import BaseLLMAdapter
from auto_finance.agents.types import Position
from auto_finance.utils.cache import CacheManager

logger = logging.getLogger(__name__)

class PortfolioAgent(BaseAgent):
    """Agent for analyzing and managing investment portfolios"""

    SYSTEM_PROMPT = """You are an expert financial advisor specializing in portfolio management and optimization. 
    Analyze the given portfolio data and provide specific, actionable recommendations for:
    1. Portfolio rebalancing
    2. Risk management
    3. Tax-efficient trading
    4. Strategic improvements
    
    Base your recommendations on:
    - Current market conditions
    - Individual stock analyses
    - Portfolio metrics and risk factors
    - Sector diversification
    - Tax implications
    
    Provide specific share counts for buy/sell recommendations and explain the reasoning behind each suggestion."""

    def __init__(
        self,
        llm_adapter: BaseLLMAdapter,
        market_tool: MarketDataTool,
        news_tool: NewsDataTool,
        analysis_agent: StockAnalysisAgent
    ):
        """Initialize portfolio agent with required dependencies"""
        self.llm_adapter = llm_adapter
        self.market_tool = market_tool
        self.news_tool = news_tool
        self.analysis_agent = analysis_agent
        logger.info("Initialized PortfolioAgent with dependencies")

    def run(self, portfolio: Portfolio, progress_callback: Optional[Callable[[int, int, str], None]] = None) -> AgentResponse:
        """Run portfolio analysis"""
        try:
            logger.info("Running portfolio agent with action: analyze")
            return self._analyze_portfolio(portfolio, progress_callback=progress_callback)
        except Exception as e:
            logger.error(f"Portfolio analysis failed: {str(e)}", exc_info=True)
            return AgentResponse.from_error(str(e))

    def _analyze_portfolio(self, portfolio: Portfolio, progress_callback: Optional[Callable[[int, int, str], None]] = None) -> AgentResponse:
        """Analyze portfolio and generate recommendations"""
        try:
            # Get individual stock analyses
            stock_analyses = {}
            cache_manager = CacheManager("stock_analysis")  # Initialize cache manager
            total_steps = len(portfolio.positions) + 1  # positions + final LLM step
            completed_steps = 0
            
            for position in portfolio.positions:
                logger.info(f"Processing position: {position.symbol}")
                if progress_callback:
                    progress_callback(completed_steps, total_steps, f"Analyzing {position.symbol}")
                
                # Try to get cached analysis
                try:
                    cached_data = cache_manager.get(position.symbol)
                    if cached_data and 'data' in cached_data:
                        logger.info(f"Using cached analysis for {position.symbol}")
                        stock_analyses[position.symbol] = cached_data['data']
                        completed_steps += 1
                        if progress_callback:
                            progress_callback(completed_steps, total_steps, f"Cached analysis for {position.symbol}")
                        continue
                except Exception as e:
                    logger.warning(f"Failed to load cached analysis for {position.symbol}: {str(e)}")

                # Only perform new analysis if cache miss or error
                analysis = self.analysis_agent.run(AnalysisRequest(symbol=position.symbol))
                if analysis.success:
                    stock_analyses[position.symbol] = analysis.data
                completed_steps += 1
                if progress_callback:
                    progress_callback(completed_steps, total_steps, f"Analyzed {position.symbol}")

            # Calculate portfolio metrics
            metrics = self._calculate_portfolio_metrics(portfolio)
            
            # Prepare data for LLM analysis
            prompt = self._prepare_portfolio_prompt(portfolio, stock_analyses, metrics)
            logger.info(f"Prompt: {prompt}")
            
            # Get LLM recommendations with graceful fallback on quota errors
            try:
                response = self.llm_adapter.invoke([
                    HumanMessage(content=self.SYSTEM_PROMPT),
                    HumanMessage(content=prompt)
                ])
                logger.info(f"Response: {response.content}")
                analysis_result = self._parse_llm_response(response.content)
            except Exception as e:
                # Fallback: no LLM output, return structure with zero recommendations
                logger.error(f"LLM invocation failed, falling back without recommendations: {str(e)}")
                analysis_result = {
                    "recommendations": [],
                    "tax_implications": [],
                    "strategy": {
                        "summary": "LLM unavailable (quota or error)",
                        "risk_management": "Review risk metrics manually",
                        "sector_advice": "Review sector weights manually"
                    }
                }
            finally:
                completed_steps = total_steps
                if progress_callback:
                    progress_callback(completed_steps, total_steps, "Finalizing results")

            logger.info(f"Analysis result: {analysis_result}")
            
            return AgentResponse.from_success(
                data={
                    "portfolio_analysis": {
                        "metrics": metrics,
                        "positions": [p.dict() for p in portfolio.positions],
                        "recommendations": analysis_result["recommendations"],
                        "tax_implications": analysis_result["tax_implications"],
                        "strategy": analysis_result["strategy"]
                    }
                },
                message="Portfolio analysis completed successfully"
            )
            
        except Exception as e:
            logger.error(f"Error in portfolio analysis: {str(e)}", exc_info=True)
            return AgentResponse.from_error(str(e))

    def _calculate_portfolio_metrics(self, portfolio: Portfolio) -> Dict[str, Any]:
        """Calculate comprehensive portfolio metrics"""
        try:
            # Calculate basic portfolio metrics
            total_value = sum(p.current_value for p in portfolio.positions)
            total_cost = sum(p.average_cost * p.shares for p in portfolio.positions)
            
            # Calculate sector weights and diversity
            sector_weights = {}
            for position in portfolio.positions:
                stock_data = self.market_tool.get_stock_data(position.symbol)
                sector = stock_data.sector or "Unknown"
                weight = (position.current_value / total_value) * 100
                sector_weights[sector] = sector_weights.get(sector, 0) + weight

            # Calculate diversity score (Herfindahl-Hirschman Index)
            diversity_score = 1 - sum((w/100) ** 2 for w in sector_weights.values())

            # Calculate returns for risk metrics
            returns = self._calculate_position_returns(portfolio)
            risk_metrics = self._calculate_risk_metrics(returns)

            # Calculate correlation matrix
            correlation_matrix = returns.corr() if not returns.empty else pd.DataFrame()

            return {
                "total_value": total_value,
                "total_cost": total_cost,
                "total_gain_loss": total_value - total_cost,
                "total_gain_loss_percent": ((total_value - total_cost) / total_cost * 100) if total_cost > 0 else 0,
                "sector_weights": sector_weights,
                "diversity_score": diversity_score,
                "risk_metrics": risk_metrics,
                "correlation": correlation_matrix.to_dict() if not correlation_matrix.empty else {},
                "position_metrics": self._calculate_position_metrics(portfolio),
                "cash_percentage": (portfolio.metrics.cash_balance / total_value * 100) if total_value > 0 else 0
            }

        except Exception as e:
            logger.error(f"Error calculating portfolio metrics: {str(e)}", exc_info=True)
            return {
                "total_value": 0,
                "total_cost": 0,
                "total_gain_loss": 0,
                "total_gain_loss_percent": 0,
                "sector_weights": {},
                "diversity_score": 0,
                "risk_metrics": self._get_default_risk_metrics(),
                "correlation": {},
                "position_metrics": {},
                "cash_percentage": 0
            }

    def _calculate_position_metrics(self, portfolio: Portfolio) -> Dict[str, Any]:
        """Calculate metrics for individual positions"""
        position_metrics = {}
        total_value = sum(p.current_value for p in portfolio.positions)
        
        for position in portfolio.positions:
            try:
                stock_data = self.market_tool.get_stock_data(position.symbol)
                weight = (position.current_value / total_value * 100) if total_value > 0 else 0
                gain_loss = position.current_value - (position.average_cost * position.shares)
                gain_loss_percent = (gain_loss / (position.average_cost * position.shares) * 100) if position.average_cost > 0 else 0
                
                position_metrics[position.symbol] = {
                    "weight": weight,
                    "gain_loss": gain_loss,
                    "gain_loss_percent": gain_loss_percent,
                    "sector": stock_data.sector or "Unknown",
                    "beta": stock_data.beta or 1.0,
                    "pe_ratio": stock_data.pe_ratio,
                    "dividend_yield": stock_data.dividend_yield
                }
            except Exception as e:
                logger.warning(f"Error calculating metrics for {position.symbol}: {str(e)}")
                position_metrics[position.symbol] = {
                    "weight": 0,
                    "gain_loss": 0,
                    "gain_loss_percent": 0,
                    "sector": "Unknown",
                    "beta": 1.0,
                    "pe_ratio": None,
                    "dividend_yield": None
                }
        
        return position_metrics

    def _calculate_position_returns(self, portfolio: Portfolio) -> pd.DataFrame:
        """Calculate historical returns for all positions"""
        try:
            # Get historical data for all positions
            position_data = {}
            for position in portfolio.positions:
                hist_data = self.market_tool.get_stock_data(position.symbol)
                if hist_data and hasattr(hist_data, 'history'):
                    position_data[position.symbol] = hist_data.history(period="1y")['Close']
            
            # Create returns DataFrame
            if position_data:
                prices_df = pd.DataFrame(position_data)
                returns_df = prices_df.pct_change().dropna()
                return returns_df
            
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error calculating position returns: {str(e)}")
            return pd.DataFrame()

    def _calculate_risk_metrics(self, returns: pd.DataFrame) -> Dict[str, Any]:
        """Calculate comprehensive risk metrics for the portfolio"""
        try:
            if returns.empty:
                return self._get_default_risk_metrics()
            
            # Calculate basic risk metrics
            volatility = returns.std() * np.sqrt(252)  # Annualized volatility
            sharpe_ratio = self._calculate_sharpe_ratio(returns)
            max_drawdown = self._calculate_max_drawdown(returns)
            
            # Calculate Value at Risk (VaR)
            var_95 = np.percentile(returns, 5)  # 95% VaR
            
            # Calculate beta if market returns are available
            beta = self._calculate_portfolio_beta(returns)
            
            return {
                "volatility": float(volatility),
                "sharpe_ratio": float(sharpe_ratio),
                "max_drawdown": float(max_drawdown),
                "value_at_risk_95": float(var_95),
                "beta": float(beta) if beta is not None else None,
                "risk_score": self._calculate_risk_score(volatility, max_drawdown, beta)
            }
        except Exception as e:
            logger.error(f"Error calculating risk metrics: {str(e)}")
            return self._get_default_risk_metrics()

    def _get_default_risk_metrics(self) -> Dict[str, Any]:
        """Return default risk metrics when calculation fails"""
        return {
            "volatility": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "value_at_risk_95": 0.0,
            "beta": 1.0,
            "risk_score": 50.0,
            "correlation_matrix": {},
            "tracking_error": 0.0,
            "information_ratio": 0.0,
            "sortino_ratio": 0.0,
            "treynor_ratio": 0.0
        }

    def _calculate_sharpe_ratio(self, returns: pd.DataFrame) -> float:
        """Calculate Sharpe ratio using risk-free rate"""
        try:
            risk_free_rate = 0.02  # Assuming 2% risk-free rate
            excess_returns = returns.mean() - (risk_free_rate / 252)  # Daily risk-free rate
            volatility = returns.std()
            return (excess_returns / volatility) * np.sqrt(252) if volatility != 0 else 0.0
        except Exception as e:
            logger.error(f"Error calculating Sharpe ratio: {str(e)}")
            return 0.0

    def _calculate_max_drawdown(self, returns: pd.DataFrame) -> float:
        """Calculate maximum drawdown"""
        try:
            cumulative_returns = (1 + returns).cumprod()
            rolling_max = cumulative_returns.expanding().max()
            drawdowns = cumulative_returns / rolling_max - 1
            return float(drawdowns.min().min())
        except Exception as e:
            logger.error(f"Error calculating max drawdown: {str(e)}")
            return 0.0

    def _calculate_portfolio_beta(self, returns: pd.DataFrame) -> Optional[float]:
        """Calculate portfolio beta against market index"""
        try:
            # Get market (S&P 500) returns
            market_data = self.market_tool.get_stock_data("SPY")
            if not market_data or not hasattr(market_data, 'history'):
                return None
            
            market_returns = market_data.history(period="1y")['Close'].pct_change().dropna()
            
            # Calculate portfolio returns
            portfolio_returns = returns.mean(axis=1)
            
            # Calculate beta
            covariance = portfolio_returns.cov(market_returns)
            market_variance = market_returns.var()
            
            return covariance / market_variance if market_variance != 0 else 1.0
        except Exception as e:
            logger.error(f"Error calculating portfolio beta: {str(e)}")
            return 1.0

    def _prepare_portfolio_prompt(self, portfolio: Portfolio, analyses: Dict, metrics: Dict) -> str:
        """Prepare focused prompt for portfolio optimization"""
        prompt = f"""Analyze this portfolio and provide specific optimization recommendations for the next 30 days.

Portfolio Metrics:
- Total Value: ${metrics['total_value']:,.2f}
- Total Gain/Loss: ${metrics['total_gain_loss']:,.2f} ({metrics['total_gain_loss_percent']:.1f}%)
- Risk Score: {metrics['risk_metrics']['risk_score']:.1f}/100
- Volatility: {metrics['risk_metrics']['volatility']:.2f}
- Sharpe Ratio: {metrics['risk_metrics']['sharpe_ratio']:.2f}
- Beta: {metrics['risk_metrics']['beta']:.2f}
- Max Drawdown: {metrics['risk_metrics']['max_drawdown']:.2f}%
- Cash Position: {metrics['cash_percentage']:.1f}%

Sector Allocation:
{self._format_sector_weights(metrics['sector_weights'])}

Current Positions:
{self._format_positions(portfolio.positions)}

Recent Analysis:
{self._format_analyses(analyses)}

IMPORTANT: Respond with a valid JSON object that follows this exact structure:
{{
    "recommendations": [
        {{
            "action": "BUY/SELL",
            "symbol": "TICKER",
            "shares": number,
            "reason": "explanation"
        }}
    ],
    "strategy": {{
        "summary": "overall strategy",
        "risk_management": "risk advice",
        "sector_advice": "sector recommendations"
    }}
}}

Focus on:
1. Rebalancing overweight/underweight positions
2. Optimizing sector allocation
3. Risk-adjusted returns

Your response must be pure JSON with no markdown or additional text."""

        return prompt

    def _format_sector_weights(self, sector_weights: Dict[str, float]) -> str:
        """Format sector weights for the prompt"""
        formatted_weights = []
        for sector, weight in sorted(sector_weights.items(), key=lambda x: x[1], reverse=True):
            formatted_weights.append(f"- {sector}: {weight:.1f}%")
        return "\n".join(formatted_weights) if formatted_weights else "No sector data available"

    def _format_positions(self, positions: List[Position]) -> str:
        """Format positions for the prompt"""
        formatted_positions = []
        for pos in sorted(positions, key=lambda x: x.current_value, reverse=True):
            position_str = (
                f"- {pos.symbol}: {pos.shares} shares\n"
                f"  Value: ${pos.current_value:,.2f} ({pos.weight:.1f}%)\n"
                f"  Cost Basis: ${pos.average_cost:,.2f}\n"
                f"  P/L: ${pos.profit_loss:,.2f} ({pos.profit_loss_percent:.1f}%)"
            )
            formatted_positions.append(position_str)
        return "\n".join(formatted_positions) if formatted_positions else "No positions available"

    def _format_analyses(self, analyses: Dict[str, Any]) -> str:
        """Format stock analyses for the prompt"""
        formatted_analyses = []
        for symbol, analysis in analyses.items():
            if isinstance(analysis, dict):
                summary = analysis.get('summary', 'No summary available')
                recommendation = analysis.get('recommendation', 'No recommendation')
                risk_factors = analysis.get('risk_factors', [])
                opportunities = analysis.get('opportunities', [])
                
                analysis_str = (
                    f"- {symbol}:\n"
                    f"  Summary: {summary}\n"
                    f"  Recommendation: {recommendation}\n"
                )
                
                if risk_factors:
                    analysis_str += "  Risk Factors:\n"
                    analysis_str += "\n".join(f"    - {risk}" for risk in risk_factors[:3])
                    analysis_str += "\n"
                    
                if opportunities:
                    analysis_str += "  Opportunities:\n"
                    analysis_str += "\n".join(f"    - {opp}" for opp in opportunities[:3])
                    
                formatted_analyses.append(analysis_str)
                
        return "\n".join(formatted_analyses) if formatted_analyses else "No analyses available"

    def _format_metrics(self, metrics: Dict[str, Any]) -> str:
        """Format portfolio metrics for the prompt"""
        try:
            risk_metrics = metrics.get('risk_metrics', {})
            return (
                f"Portfolio Metrics:\n"
                f"- Total Value: ${metrics.get('total_value', 0):,.2f}\n"
                f"- Total Gain/Loss: ${metrics.get('total_gain_loss', 0):,.2f} "
                f"({metrics.get('total_gain_loss_percent', 0):.1f}%)\n"
                f"- Risk Score: {risk_metrics.get('risk_score', 0):.1f}/100\n"
                f"- Volatility: {risk_metrics.get('volatility', 0):.2f}\n"
                f"- Sharpe Ratio: {risk_metrics.get('sharpe_ratio', 0):.2f}\n"
                f"- Beta: {risk_metrics.get('beta', 1.0):.2f}\n"
                f"- Max Drawdown: {risk_metrics.get('max_drawdown', 0):.1f}%\n"
                f"- Cash Position: {metrics.get('cash_percentage', 0):.1f}%"
            )
        except Exception as e:
            logger.error(f"Error formatting metrics: {str(e)}")
            return "Error formatting metrics"

    def _parse_llm_response(self, response_content: str) -> Dict[str, Any]:
        """Parse LLM response with improved error handling"""
        try:
            # Remove any markdown code block markers if present
            clean_content = response_content.replace('```json', '').replace('```', '').strip()
            
            # Parse JSON response
            result = json.loads(clean_content)
            
            # Validate and clean recommendations
            recommendations = []
            for rec in result.get("recommendations", []):
                if all(k in rec for k in ["action", "symbol", "shares", "reason"]):
                    try:
                        recommendations.append({
                            "action": str(rec["action"]).upper(),
                            "symbol": str(rec["symbol"]).upper(),
                            "shares": abs(int(rec["shares"])),  # Ensure positive integer
                            "reason": str(rec["reason"]).strip()
                        })
                    except (ValueError, TypeError) as e:
                        logger.warning(f"Invalid recommendation format: {str(e)}")
                        continue
            
            # Validate and clean tax implications
            tax_implications = []
            for tax in result.get("tax_implications", []):
                if all(k in tax for k in ["action", "tax_impact", "mitigation"]):
                    tax_implications.append({
                        "action": str(tax["action"]).strip(),
                        "tax_impact": str(tax["tax_impact"]).strip(),
                        "mitigation": str(tax["mitigation"]).strip()
                    })
            
            # Validate and clean strategy
            strategy = result.get("strategy", {})
            if not isinstance(strategy, dict):
                strategy = {}
            
            cleaned_result = {
                "recommendations": recommendations,
                "tax_implications": tax_implications,
                "strategy": {
                    "summary": str(strategy.get("summary", "")).strip(),
                    "risk_management": str(strategy.get("risk_management", "")).strip(),
                    "sector_advice": str(strategy.get("sector_advice", "")).strip()
                }
            }
            
            # Validate we have at least some recommendations
            if not cleaned_result["recommendations"]:
                logger.warning("No valid recommendations found in LLM response")
            
            return cleaned_result
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {str(e)}")
            return self._get_default_response()
        except Exception as e:
            logger.error(f"Error parsing LLM response: {str(e)}")
            return self._get_default_response()

    def _get_default_response(self) -> Dict[str, Any]:
        """Return default response structure when parsing fails"""
        return {
            "recommendations": [],
            "tax_implications": [],
            "strategy": {
                "summary": "Failed to generate recommendations",
                "risk_management": "Unable to provide risk management advice",
                "sector_advice": "Unable to provide sector allocation advice"
            }
        }

    def _calculate_risk_score(self, volatility: float, max_drawdown: float, beta: Optional[float]) -> float:
        """Calculate a comprehensive risk score (0-100)"""
        try:
            # Normalize metrics to 0-1 scale
            vol_score = min(1.0, volatility / 0.4)  # 40% annual volatility as max
            drawdown_score = min(1.0, abs(max_drawdown) / 0.3)  # 30% drawdown as max
            beta_score = min(1.0, abs(beta if beta else 1.0) / 2.0)  # beta of 2 as max

            # Weight the components (adjust weights as needed)
            weighted_score = (
                0.4 * vol_score +      # 40% weight on volatility
                0.4 * drawdown_score + # 40% weight on drawdown
                0.2 * beta_score       # 20% weight on beta
            )

            # Convert to 0-100 scale
            return weighted_score * 100

        except Exception as e:
            logger.error(f"Error calculating risk score: {str(e)}")
            return 50.0  # Return middle score as default