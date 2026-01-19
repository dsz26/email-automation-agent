"""
Configuration management utilities.
"""
from models.schemas import SystemConfig
from dotenv import load_dotenv
import os

# Default configuration values
DEFAULT_MAX_REWRITE_LOOPS = 3
DEFAULT_MIN_QUALITY_SCORE = 7.0


def load_config() -> SystemConfig:
    """
    Load system configuration from environment variables.
    
    Returns:
        SystemConfig object
    """
    # Load environment variables from .env file
    load_dotenv()
    
    # Get configuration from environment
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found in environment. "
            "Please create a .env file with your API key."
        )
    
    config = SystemConfig(
        openai_api_key=api_key,
        model_name=os.getenv("MODEL_NAME", "gpt-4o-mini"),
        temperature=float(os.getenv("TEMPERATURE", "0.3")),
        max_tokens=int(os.getenv("MAX_TOKENS", "1000")),
        enable_rag=os.getenv("ENABLE_RAG", "true").lower() == "true",
        human_review_threshold=float(os.getenv("HUMAN_REVIEW_THRESHOLD", "0.7")),
        max_review_iterations=int(os.getenv("MAX_REVIEW_ITERATIONS", str(DEFAULT_MAX_REWRITE_LOOPS))),
        min_quality_score=float(os.getenv("MIN_QUALITY_SCORE", str(DEFAULT_MIN_QUALITY_SCORE)))
    )
    
    return config


def validate_config(config: SystemConfig) -> bool:
    """
    Validate configuration settings.
    
    Args:
        config: Configuration to validate
        
    Returns:
        True if valid, raises ValueError otherwise
    """
    if not config.openai_api_key:
        raise ValueError("OpenAI API key is required")
    
    if not config.openai_api_key.startswith("sk-"):
        raise ValueError("Invalid OpenAI API key format")
    
    if config.temperature < 0 or config.temperature > 2:
        raise ValueError("Temperature must be between 0 and 2")
    
    if config.max_tokens < 100:
        raise ValueError("max_tokens must be at least 100")
    
    if config.human_review_threshold < 0 or config.human_review_threshold > 1:
        raise ValueError("human_review_threshold must be between 0 and 1")
    
    if config.max_review_iterations < 1 or config.max_review_iterations > 10:
        raise ValueError("max_review_iterations must be between 1 and 10")
    
    if config.min_quality_score < 0 or config.min_quality_score > 10:
        raise ValueError("min_quality_score must be between 0 and 10")
    
    return True
