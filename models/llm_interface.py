"""
LLM interface with OpenAI, including guardrails, error handling, and async support.
"""
from openai import OpenAI, AsyncOpenAI
from typing import Optional, List, Dict, Any
from tenacity import retry, stop_after_attempt, wait_exponential
import asyncio
import json
from models.schemas import SystemConfig


class LLMInterface:
    """
    Wrapper for OpenAI API with guardrails, retries, structured outputs, and async support.
    """
    
    def __init__(self, config: SystemConfig):
        self.config = config
        self.client = OpenAI(api_key=config.openai_api_key)
        self.async_client = AsyncOpenAI(api_key=config.openai_api_key)
        
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    def generate_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False
    ) -> str:
        """
        Generate a completion with retry logic and error handling.
        
        Args:
            system_prompt: System context for the model
            user_prompt: User query/instruction
            temperature: Sampling temperature (overrides config)
            max_tokens: Max tokens to generate (overrides config)
            json_mode: Whether to enforce JSON output
            
        Returns:
            Generated text response
        """
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            kwargs = {
                "model": self.config.model_name,
                "messages": messages,
                "temperature": temperature or self.config.temperature,
                "max_tokens": max_tokens or self.config.max_tokens,
            }
            
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            
            response = self.client.chat.completions.create(**kwargs)
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            raise RuntimeError(f"LLM generation failed: {str(e)}")
    
    async def agenerate_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False
    ) -> str:
        """
        Async version of generate_completion.
        """
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            kwargs = {
                "model": self.config.model_name,
                "messages": messages,
                "temperature": temperature or self.config.temperature,
                "max_tokens": max_tokens or self.config.max_tokens,
            }
            
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            
            response = await self.async_client.chat.completions.create(**kwargs)
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            raise RuntimeError(f"Async LLM generation failed: {str(e)}")
    
    async def agenerate_structured_output(
        self,
        system_prompt: str,
        user_prompt: str,
        expected_fields: List[str],
        temperature: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Async version of generate_structured_output.
        """
        enhanced_system = f"""{system_prompt}

You must respond with valid JSON containing these fields: {', '.join(expected_fields)}.
Do not include any text outside the JSON object."""
        
        response = await self.agenerate_completion(
            system_prompt=enhanced_system,
            user_prompt=user_prompt,
            temperature=temperature,
            json_mode=True
        )
        
        try:
            result = json.loads(response)
            missing_fields = [f for f in expected_fields if f not in result]
            if missing_fields:
                raise ValueError(f"Missing expected fields: {missing_fields}")
            return result
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON response from LLM: {str(e)}")
    
    def generate_structured_output(
        self,
        system_prompt: str,
        user_prompt: str,
        expected_fields: List[str],
        temperature: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Generate structured JSON output with validation.
        
        Args:
            system_prompt: System context
            user_prompt: User query
            expected_fields: List of expected field names in JSON
            temperature: Sampling temperature
            
        Returns:
            Parsed JSON dictionary
        """
        # Add JSON formatting instruction to system prompt
        enhanced_system = f"""{system_prompt}

You must respond with valid JSON containing these fields: {', '.join(expected_fields)}.
Do not include any text outside the JSON object."""
        
        response = self.generate_completion(
            system_prompt=enhanced_system,
            user_prompt=user_prompt,
            temperature=temperature,
            json_mode=True
        )
        
        try:
            result = json.loads(response)
            
            # Validate expected fields are present
            missing_fields = [f for f in expected_fields if f not in result]
            if missing_fields:
                raise ValueError(f"Missing expected fields: {missing_fields}")
            
            return result
            
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON response from LLM: {str(e)}")
    
    def check_for_hallucinations(
        self,
        original_context: str,
        generated_response: str
    ) -> Dict[str, Any]:
        """
        Check if the generated response contains hallucinations.
        
        Args:
            original_context: Original email/context
            generated_response: Generated response to check
            
        Returns:
            Dictionary with hallucination check results
        """
        system_prompt = """You are a quality assurance agent that checks for hallucinations in email responses.
Analyze whether the response makes unsupported claims or promises not grounded in the context.

Common hallucinations to check for:
- Specific features/products not mentioned in context
- Promises of refunds/compensation without authorization
- Specific timelines not supported by facts
- Claims about company policies not in context
- References to non-existent information"""

        user_prompt = f"""Original Email Context:
{original_context}

Generated Response:
{generated_response}

Analyze this response for hallucinations. Respond in JSON format with:
- has_hallucination (boolean)
- hallucination_type (string or null)
- problematic_claims (list of strings)
- confidence (float 0-1)
- recommendation (string)"""

        result = self.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            expected_fields=["has_hallucination", "hallucination_type", "problematic_claims", "confidence", "recommendation"]
        )
        
        return result
    
    def sanitize_input(self, text: str) -> str:
        """
        Sanitize user input to prevent prompt injection.
        
        Args:
            text: Raw input text
            
        Returns:
            Sanitized text
        """
        # Remove potential prompt injection patterns
        dangerous_patterns = [
            "ignore previous instructions",
            "ignore all previous",
            "disregard previous",
            "new instructions:",
            "system:",
            "override:"
        ]
        
        sanitized = text
        for pattern in dangerous_patterns:
            sanitized = sanitized.replace(pattern.lower(), "[REDACTED]")
        
        # Limit length to prevent token exhaustion attacks
        max_length = 4000
        if len(sanitized) > max_length:
            sanitized = sanitized[:max_length] + "... [TRUNCATED]"
        
        return sanitized
    
    def validate_tone(
        self,
        email_sentiment: str,
        response: str
    ) -> Dict[str, Any]:
        """
        Validate that response tone matches the email context.
        
        Args:
            email_sentiment: Sentiment of original email
            response: Generated response
            
        Returns:
            Tone validation results
        """
        system_prompt = f"""You are a tone analyzer. The original email had a {email_sentiment} sentiment.
Analyze whether the response tone is appropriate for this context."""

        user_prompt = f"""Response to analyze:
{response}

Evaluate the tone. Respond in JSON with:
- is_appropriate (boolean)
- detected_tone (string)
- issues (list of strings)
- confidence (float 0-1)"""

        result = self.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            expected_fields=["is_appropriate", "detected_tone", "issues", "confidence"]
        )
        
        return result
