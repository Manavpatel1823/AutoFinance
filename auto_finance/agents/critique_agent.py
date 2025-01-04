from typing import Dict, List
from auto_finance.agents.base import BaseAgent
from auto_finance.agents.types import AgentResponse
from langchain.schema import HumanMessage

class CritiqueAgent(BaseAgent):
    """Agent for critiquing portfolio analysis and recommendations"""
    
    def run(self, analysis_data: Dict) -> AgentResponse:
        """
        Required implementation of BaseAgent's run method
        
        Args:
            analysis_data: Dictionary containing portfolio analysis and recommendations
        
        Returns:
            AgentResponse containing critique results
        """
        try:
            critique_results = self.evaluate(analysis_data)
            return AgentResponse(
                success=True,
                message="Portfolio critique completed successfully",
                data=critique_results
            )
        except Exception as e:
            return AgentResponse(
                success=False,
                message=f"Portfolio critique failed: {str(e)}",
                error=str(e)
            )
    
    def evaluate(self, analysis_data: Dict) -> Dict:
        """
        Evaluate portfolio analysis and recommendations
        """
        prompt = self._prepare_critique_prompt(analysis_data)
        response = self.llm_adapter.invoke([HumanMessage(content=prompt)])
        
        return {
            "quality_score": self._extract_quality_score(response.content),
            "concerns": self._extract_concerns(response.content),
            "validation_results": self._validate_recommendations(
                analysis_data.get("optimization", {}).get("recommendations", [])
            ),
            "summary": response.content
        }
    
    def _prepare_critique_prompt(self, analysis_data: Dict) -> str:
        """Prepare prompt for critique analysis"""
        return f"""
        Please evaluate the following portfolio analysis and recommendations:
        
        Portfolio Analysis:
        {analysis_data.get('portfolio_analysis', {})}
        
        Optimization Recommendations:
        {analysis_data.get('optimization', {})}
        
        Please provide:
        1. A quality score (0-100)
        2. Any concerns or potential issues
        3. Validation of the recommendations
        4. Overall assessment
        """
    
    def _extract_quality_score(self, response: str) -> float:
        """Extract quality score from response"""
        # Implement logic to extract score
        return 85.0  # Placeholder
    
    def _extract_concerns(self, response: str) -> List[str]:
        """Extract concerns from response"""
        # Implement logic to extract concerns
        return []  # Placeholder
    
    def _validate_recommendations(self, recommendations: List) -> Dict:
        """Validate recommendations"""
        return {
            "valid_count": len(recommendations),
            "issues": [],
            "passed_validation": True
        } 