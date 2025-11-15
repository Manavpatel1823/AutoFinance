from typing import Dict, List, Any, Optional
from langchain_core.messages import HumanMessage
import logging
import json
from datetime import datetime

class DateTimeEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)

from auto_finance.agents.base import BaseAgent
from auto_finance.agents.types import AgentResponse, Portfolio, PortfolioRecommendation
from auto_finance.llm.base import BaseLLMAdapter

logger = logging.getLogger(__name__)

class RecommenderAgent(BaseAgent):
    """Agent for generating portfolio recommendations"""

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

    def __init__(self, llm_adapter: BaseLLMAdapter):
        """Initialize the recommender agent"""
        super().__init__(llm_adapter=llm_adapter)
        self.logger = logging.getLogger(__name__)
        self.logger.info("Initialized RecommenderAgent")

    def run(self, portfolio_data: Dict, critique_feedback: Dict = None) -> AgentResponse:
        """
        Generate portfolio recommendations, optionally incorporating critique feedback
        
        Args:
            portfolio_data: Dictionary containing portfolio analysis data
            critique_feedback: Optional feedback from critique agent to refine recommendations
            
        Returns:
            AgentResponse containing recommendations
        """
        try:
            prompt = self._prepare_recommendation_prompt(portfolio_data, critique_feedback)
            self.logger.debug(f"Recommender prompt: {prompt}")
            
            response = self.llm_adapter.invoke([
                HumanMessage(content=self.SYSTEM_PROMPT),
                HumanMessage(content=prompt)
            ])
            logger.info(f"Response: {response.content}")
            if not response or not response.content:
                self.logger.error("Empty response from LLM")
                return AgentResponse.from_success(
                    data=self._get_default_response(),
                    message="No recommendations generated"
                )
            
            self.logger.debug(f"LLM response: {response.content}")
            
            try:
                recommendations = self._parse_recommendations(response.content)
                return AgentResponse.from_success(
                    data=recommendations,
                    message="Portfolio recommendations generated successfully"
                )
            except Exception as e:
                self.logger.error(f"Error parsing recommendations: {str(e)}")
                return AgentResponse.from_success(
                    data=self._get_default_response(),
                    message=f"Error parsing recommendations: {str(e)}"
                )
                
        except Exception as e:
            self.logger.error(f"Error generating recommendations: {str(e)}", exc_info=True)
            return AgentResponse.from_error(str(e))

    def _prepare_recommendation_prompt(self, portfolio_data: Dict, critique_feedback: Optional[Dict] = None) -> str:
        """Prepare prompt for generating recommendations"""
        prompt = """You must respond with a valid JSON object and nothing else. No explanations, no markdown formatting.

The JSON object must follow this exact structure:
{
    "recommendations": [
        {
            "action": "BUY|SELL|HOLD",
            "symbol": "stock symbol",
            "shares": number,
            "reason": "detailed explanation for this recommendation",
            "priority": "HIGH|MEDIUM|LOW",
            "expected_impact": "description of expected portfolio impact"
        }
    ],
    "strategy": {
        "overview": "brief overview of the overall strategy",
        "risk_management": "description of risk management considerations",
        "timeline": "recommended timeline for implementing changes"
    }
}

Based on the following portfolio data, generate actionable recommendations:

Portfolio Summary:
"""
        prompt += json.dumps(portfolio_data, indent=2, cls=DateTimeEncoder)

        if critique_feedback:
            prompt += "\n\nPrevious Critique Feedback:\n"
            prompt += json.dumps(critique_feedback, indent=2, cls=DateTimeEncoder)
            prompt += "\nPlease address the concerns and questions raised in the critique."

        prompt += """

Focus on:
1. Portfolio rebalancing needs
2. Risk management
3. Tax efficiency
4. Market opportunities
5. Cost considerations

Remember: Your response must be a single JSON object with no additional text or formatting."""

        return prompt

    def _parse_recommendations(self, response_content: str) -> Dict:
        """Parse the recommendations response into structured format"""
        try:
            # Remove any markdown code block markers if present
            clean_content = response_content.replace('```json', '').replace('```', '').strip()
            
            # Try to find complete JSON object
            start_idx = clean_content.find("{")
            if start_idx == -1:
                raise ValueError("No JSON object found in response")
                
            # Track nested braces to find the proper end of the JSON object
            brace_count = 0
            end_idx = -1
            
            for i in range(start_idx, len(clean_content)):
                if clean_content[i] == '{':
                    brace_count += 1
                elif clean_content[i] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i
                        break
            
            if end_idx == -1:
                raise ValueError("Incomplete JSON object in response")
                
            clean_content = clean_content[start_idx:end_idx + 1]
            
            # Parse JSON response
            result = json.loads(clean_content)
            
            # Validate and clean the response
            cleaned_result = {
                "recommendations": [],
                "strategy": {
                    "overview": "",
                    "risk_management": "",
                    "timeline": ""
                }
            }
            
            # Process recommendations
            for rec in result.get("recommendations", []):
                if all(k in rec for k in ["action", "symbol", "shares", "reason", "priority", "expected_impact"]):
                    cleaned_rec = {
                        "action": str(rec["action"]).upper(),
                        "symbol": str(rec["symbol"]).upper(),
                        "shares": abs(int(rec["shares"])),
                        "reason": str(rec["reason"]),
                        "priority": str(rec["priority"]).upper(),
                        "expected_impact": str(rec["expected_impact"])
                    }
                    # Validate action and priority
                    if cleaned_rec["action"] in ["BUY", "SELL", "HOLD"] and \
                       cleaned_rec["priority"] in ["HIGH", "MEDIUM", "LOW"]:
                        cleaned_result["recommendations"].append(cleaned_rec)
            
            # Process strategy
            strategy = result.get("strategy", {})
            cleaned_result["strategy"] = {
                "overview": str(strategy.get("overview", "")),
                "risk_management": str(strategy.get("risk_management", "")),
                "timeline": str(strategy.get("timeline", ""))
            }
            
            return cleaned_result
            
        except Exception as e:
            self.logger.error(f"Error parsing recommendations response: {str(e)}")
            return self._get_default_response()

    def _get_default_response(self) -> Dict:
        """Return default response when parsing fails"""
        return {
            "recommendations": [
                {
                    "action": "HOLD",
                    "symbol": "ALL",
                    "shares": 0,
                    "reason": "Unable to generate recommendations due to parsing error",
                    "priority": "LOW",
                    "expected_impact": "No immediate changes recommended"
                }
            ],
            "strategy": {
                "overview": "Please review portfolio manually",
                "risk_management": "Maintain current risk management approach",
                "timeline": "Review after resolving recommendation generation issues"
            }
        } 