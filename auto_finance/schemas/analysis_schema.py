from typing import List, Optional
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Union
from pydantic import BaseModel, Field, validator
import json
import re

class FundamentalAnalysis(BaseModel):
    valuation: str = Field(..., min_length=1)
    growth_potential: str = Field(..., min_length=1)
    financial_health: str = Field(..., min_length=1)
    competitive_position: str = Field(..., min_length=1)
    industry_outlook: str = Field(..., min_length=1)

class PriceTargets(BaseModel):
    short_term: Optional[float] = Field(None)
    medium_term: Optional[float] = Field(None)
    long_term: Optional[float] = Field(None)
    
    @validator('*', pre=True)
    def parse_price_target(cls, v):
        if v is None or v == 'N/A':
            return None
        
        # Handle price ranges by taking the average
        if isinstance(v, str):
            # Try to extract numbers from string like "590-600"
            numbers = re.findall(r'\d+(?:\.\d+)?', v)
            if numbers:
                return sum(float(x) for x in numbers) / len(numbers)
        
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

class TechnicalAnalysis(BaseModel):
    trend: str = Field(
        ...,
        description="Overall trend analysis"
    )
    support_levels: List[float] = Field(
        default=[],
        description="Key support price levels"
    )
    resistance_levels: List[float] = Field(
        default=[],
        description="Key resistance price levels"
    )
    momentum: str = Field(
        ...,
        description="Momentum analysis",
        min_length=1
    )
    volume_analysis: str = Field(
        ...,
        description="Volume trend analysis",
        min_length=1
    )
    
    @validator('trend', pre=True)
    def validate_trend(cls, v):
        valid_trends = {'bullish', 'bearish', 'neutral', 'sideways'}
        v_lower = v.lower()
        for trend in valid_trends:
            if trend in v_lower:
                return trend
        return 'neutral'  # default to neutral if no valid trend found

    @validator('support_levels', 'resistance_levels', pre=True)
    def validate_price_levels(cls, v):
        if not v:
            return []
        
        # Convert all values to float, filter out invalid ones
        valid_levels = []
        for level in v:
            try:
                valid_levels.append(float(level))
            except (ValueError, TypeError):
                continue
        return valid_levels

class NewsAnalysis(BaseModel):
    overall_sentiment: str = Field(...)
    key_developments: List[str] = Field(default=[])
    market_perception: str = Field(..., min_length=1)
    
    @validator('overall_sentiment', pre=True)
    def validate_sentiment(cls, v):
        valid_sentiments = {'positive', 'negative', 'neutral', 'mixed'}
        v_lower = v.lower()
        for sentiment in valid_sentiments:
            if sentiment in v_lower:
                return sentiment
        return 'neutral'  # default to neutral if no valid sentiment found

class StockAnalysisResponse(BaseModel):
    """Schema for stock analysis response"""
    recommendation: str = Field(...)
    confidence_level: float = Field(
        ...,
        ge=0.0,
        le=1.0
    )
    summary: str = Field(
        ...,
        min_length=1,
        max_length=5000
    )
    technical_analysis: TechnicalAnalysis
    fundamental_analysis: FundamentalAnalysis
    news_analysis: NewsAnalysis
    risk_factors: List[str] = Field(default=[])
    opportunities: List[str] = Field(default=[])
    price_targets: PriceTargets

    @validator('recommendation', pre=True)
    def validate_recommendation(cls, v):
        valid_recommendations = {'BUY', 'HOLD', 'SELL'}
        v_upper = v.upper()
        for rec in valid_recommendations:
            if rec in v_upper:
                return rec
        return 'HOLD'  # default to HOLD if no valid recommendation found

    @validator('confidence_level', pre=True)
    def validate_confidence(cls, v):
        try:
            v = float(v)
            return max(0.0, min(1.0, v))  # Clamp between 0 and 1
        except (TypeError, ValueError):
            return 0.5  # Default confidence if invalid

    @classmethod
    def parse_raw_response(cls, response_text: str) -> 'StockAnalysisResponse':
        """Parse and validate raw LLM response"""
        try:
            # Extract JSON from response text
            json_str = cls._extract_json(response_text)
            data = json.loads(json_str)
            
            # Clean and normalize the data
            cls._normalize_data(data)
            
            # Convert back to JSON
            cleaned_json = json.dumps(data)
            
            # Parse and validate
            return cls.parse_raw(cleaned_json)
        except Exception as e:
            raise ValueError(f"Failed to parse LLM response: {str(e)}")

    @staticmethod
    def _normalize_data(data: dict) -> None:
        """Normalize and clean data before validation"""
        # Ensure price_targets exist and have proper structure
        if 'price_targets' not in data:
            data['price_targets'] = {}
        
        for field in ['short_term', 'medium_term', 'long_term']:
            if field not in data['price_targets']:
                data['price_targets'][field] = None
        
        # Ensure required sections exist
        for section in ['technical_analysis', 'fundamental_analysis', 'news_analysis']:
            if section not in data:
                data[section] = {}
        
        # Ensure lists exist
        if 'risk_factors' not in data:
            data['risk_factors'] = []
        if 'opportunities' not in data:
            data['opportunities'] = []
    
    @staticmethod
    def _extract_json(text: str) -> str:
        """Extract JSON from text that might contain other content"""
        try:
            # Try to find JSON block
            start_idx = text.find('{')
            end_idx = text.rfind('}') + 1
            if start_idx == -1 or end_idx == 0:
                raise ValueError("No JSON object found in response")
            
            json_str = text[start_idx:end_idx]
            # Validate JSON is parseable
            json.loads(json_str)
            return json_str
        except Exception as e:
            raise ValueError(f"Failed to extract valid JSON: {str(e)}")
        