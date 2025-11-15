from typing import Dict, List, Any, Annotated, TypedDict
from langchain_core.messages import HumanMessage
import logging
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
import operator

from auto_finance.agents.recommender_agent import RecommenderAgent
from auto_finance.agents.critique_agent import CritiqueAgent
from auto_finance.agents.types import AgentResponse

logger = logging.getLogger(__name__)

class PortfolioState(TypedDict):
    """State maintained between nodes in the portfolio graph"""
    portfolio_data: Dict
    recommendations: Dict
    critique: Dict
    iteration: int
    max_iterations: int
    critique_history: List[Dict]
    should_continue: bool  # Added to control graph flow

def create_portfolio_graph(
    recommender: RecommenderAgent,
    critique_agent: CritiqueAgent,
    max_iterations: int = 5
) -> StateGraph:
    """Create the portfolio optimization graph"""
    
    # Define the nodes
    def generate_recommendations(state: PortfolioState) -> PortfolioState:
        """Node for generating recommendations"""
        logger.info(f"Generating recommendations (iteration {state['iteration']})")
        
        # Get critique feedback from previous iteration if available
        critique_feedback = state.get('critique', None)
        
        # Generate recommendations
        result = recommender.run(
            portfolio_data=state['portfolio_data'],
            critique_feedback=critique_feedback
        )
        
        if not result.success:
            logger.error("Failed to generate recommendations")
            return {
                **state,
                "recommendations": recommender._get_default_response(),
                "should_continue": False  # Stop if we can't generate recommendations
            }
        
        return {
            **state,
            "recommendations": result.data,
            "should_continue": True
        }

    def critique_recommendations(state: PortfolioState) -> PortfolioState:
        """Node for critiquing recommendations"""
        logger.info(f"Critiquing recommendations (iteration {state['iteration']})")
        
        result = critique_agent.run({
            "portfolio_analysis": state['portfolio_data'],
            "recommendations": state['recommendations']["recommendations"],
            "strategy": state['recommendations']["strategy"]
        })
        
        if not result.success:
            logger.error("Failed to generate critique")
            return {
                **state,
                "critique": critique_agent._get_default_response(),
                "should_continue": False  # Stop if we can't generate critique
            }
        
        # Update state with critique results and history
        critique_data = result.data
        new_history = state['critique_history'] + [{
            "iteration": state['iteration'],
            "critique": critique_data
        }]
        
        # Check if we should continue
        should_continue = True
        if state['iteration'] >= state['max_iterations']:
            logger.info(f"Reached max iterations ({state['max_iterations']})")
            should_continue = False
        elif critique_data['quality_score'] >= 90:
            logger.info("Achieved high quality score")
            should_continue = False
        elif critique_data['validation']['passed']:
            high_severity_concerns = [
                c for c in critique_data['concerns'] 
                if c['severity'] == 'high'
            ]
            if not high_severity_concerns:
                logger.info("Validation passed with no high severity concerns")
                should_continue = False
        
        return {
            **state,
            "critique": critique_data,
            "critique_history": new_history,
            "iteration": state['iteration'] + 1,
            "should_continue": should_continue
        }

    def should_continue(state: PortfolioState) -> str:
        """Edge condition for determining whether to continue iterating"""
        if not state.get('should_continue', True):
            logger.info("Stopping due to state condition")
            return "end"
        
        logger.info("Continuing to next iteration")
        return "continue"

    # Create the graph
    workflow = StateGraph(PortfolioState)
    
    # Add nodes
    workflow.add_node("generate", generate_recommendations)
    workflow.add_node("critique_node", critique_recommendations)
    
    # Add edges
    workflow.add_edge("generate", "critique_node")
    workflow.add_conditional_edges(
        "critique_node",
        should_continue,
        {
            "continue": "generate",
            "end": END
        }
    )
    
    # Set entry point
    workflow.set_entry_point("generate")
    
    return workflow

def run_portfolio_graph(
    portfolio_data: Dict,
    recommender: RecommenderAgent,
    critique_agent: CritiqueAgent,
    max_iterations: int = 5
) -> AgentResponse:
    """Run the portfolio optimization graph"""
    try:
        # Create initial state
        initial_state = PortfolioState(
            portfolio_data=portfolio_data,
            recommendations={},
            critique={},
            iteration=0,
            max_iterations=max_iterations,
            critique_history=[],
            should_continue=True  # Initialize to True
        )
        
        # Create and compile the graph
        graph = create_portfolio_graph(
            recommender=recommender,
            critique_agent=critique_agent,
            max_iterations=max_iterations
        )
        app = graph.compile()
        
        # Run the graph
        final_state = app.invoke(initial_state)
        
        # Extract results
        return AgentResponse.from_success(
            data={
                "recommendations": final_state["recommendations"],
                "strategy": final_state["recommendations"]["strategy"],
                "critique_history": final_state["critique_history"],
                "iterations": final_state["iteration"]
            },
            message="Portfolio optimization completed successfully"
        )
        
    except Exception as e:
        logger.error(f"Error running portfolio graph: {str(e)}", exc_info=True)
        return AgentResponse.from_error(str(e)) 