from pydantic import BaseModel
from typing import Any, Dict, Optional

class AgentResponse(BaseModel):
    success: bool
    data: Dict[str, Any]
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert response to dictionary"""
        return self.model_dump()

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AgentResponse':
        """Create response from dictionary"""
        return cls(**data)

    @classmethod
    def success_response(cls, data: Dict[str, Any]) -> 'AgentResponse':
        """Create a successful response"""
        return cls(success=True, data=data, error=None)

    @classmethod
    def error_response(cls, error: str) -> 'AgentResponse':
        """Create an error response"""
        return cls(success=False, data={}, error=error)

    class Config:
        arbitrary_types_allowed = True 