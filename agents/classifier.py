"""
Classifier Agent: Analyzes incoming emails for urgency, sentiment, and category.
"""
from models.schemas import (
    IncomingEmail, EmailClassification, UrgencyLevel, 
    SentimentType, EmailCategory, AgentContext
)
from models.llm_interface import LLMInterface
from typing import Dict, Any
import json


class ClassifierAgent:
    """
    Agent responsible for classifying emails by urgency, sentiment, and category.
    Includes confidence scoring and reasoning for transparency.
    """
    
    def __init__(self, llm: LLMInterface):
        self.llm = llm
        self.name = "ClassifierAgent"
    
    def classify(self, context: AgentContext) -> EmailClassification:
        """
        Classify an email with comprehensive analysis.
        
        Args:
            context: Agent context containing the email
            
        Returns:
            EmailClassification with full analysis
        """
        email = context.email
        
        # Sanitize email content
        sanitized_subject = self.llm.sanitize_input(email.subject)
        sanitized_body = self.llm.sanitize_input(email.body)
        
        system_prompt = """You are an expert email classification agent for customer service.
Your role is to analyze incoming customer emails and classify them accurately.

Classification criteria:

URGENCY LEVELS:
- critical: System down, data loss, security breach, legal threats, deadline < 24 hours
- high: Service disruption, payment issues, angry customer, deadline < 3 days
- medium: Feature not working, billing questions, general complaints
- low: General inquiries, feature requests, feedback

SENTIMENT:
- positive: Happy, grateful, complimentary
- neutral: Factual, informational
- negative: Disappointed, unsatisfied
- frustrated: Angry, demanding, multiple complaints

CATEGORY:
- support: Technical issues, how-to questions, troubleshooting
- sales: Pricing, plans, product inquiries, demos
- billing: Payments, invoices, refunds, subscriptions
- complaint: Service quality issues, dissatisfaction
- feature_request: Suggestions, enhancements
- general: Other inquiries

Provide detailed reasoning for each classification decision."""

        user_prompt = f"""Analyze this customer email:

From: {email.sender}
Subject: {sanitized_subject}

Body:
{sanitized_body}

Classify this email and respond in JSON format with:
- urgency: one of [critical, high, medium, low]
- sentiment: one of [positive, neutral, negative, frustrated]
- category: one of [support, sales, billing, complaint, feature_request, general]
- priority_score: float 0-10 (10 being highest priority)
- key_issues: list of main issues/topics in the email
- requires_human_review: boolean (true if sensitive/complex)
- confidence_score: float 0-1 (your confidence in this classification)
- reasoning: detailed explanation of your classification"""

        result = self.llm.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            expected_fields=[
                "urgency", "sentiment", "category", "priority_score",
                "key_issues", "requires_human_review", "confidence_score", "reasoning"
            ],
            temperature=0.1  # Low temperature for consistent classification
        )
        
        # Validate and create classification
        classification = EmailClassification(
            email_id=email.email_id,
            urgency=UrgencyLevel(result["urgency"]),
            sentiment=SentimentType(result["sentiment"]),
            category=EmailCategory(result["category"]),
            priority_score=float(result["priority_score"]),
            key_issues=result["key_issues"],
            requires_human_review=result["requires_human_review"],
            confidence_score=float(result["confidence_score"]),
            reasoning=result["reasoning"]
        )
        
        # Update context
        context.classification = classification
        context.add_to_history(f"{self.name}: Classified as {classification.category.value} - {classification.urgency.value} urgency")
        
        return classification
    
    def calculate_priority_score(
        self,
        urgency: UrgencyLevel,
        sentiment: SentimentType,
        category: EmailCategory
    ) -> float:
        """
        Calculate a numerical priority score based on classification.
        This provides a fallback if LLM doesn't generate a good score.
        
        Returns:
            Priority score between 0-10
        """
        # Base scores
        urgency_scores = {
            UrgencyLevel.CRITICAL: 10.0,
            UrgencyLevel.HIGH: 7.5,
            UrgencyLevel.MEDIUM: 5.0,
            UrgencyLevel.LOW: 2.5
        }
        
        sentiment_multipliers = {
            SentimentType.FRUSTRATED: 1.3,
            SentimentType.NEGATIVE: 1.15,
            SentimentType.NEUTRAL: 1.0,
            SentimentType.POSITIVE: 0.9
        }
        
        category_multipliers = {
            EmailCategory.COMPLAINT: 1.2,
            EmailCategory.BILLING: 1.15,
            EmailCategory.SUPPORT: 1.1,
            EmailCategory.SALES: 1.0,
            EmailCategory.FEATURE_REQUEST: 0.9,
            EmailCategory.GENERAL: 0.85
        }
        
        score = urgency_scores[urgency]
        score *= sentiment_multipliers[sentiment]
        score *= category_multipliers[category]
        
        return min(10.0, max(0.0, score))
