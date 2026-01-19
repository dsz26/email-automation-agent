"""
Models package - Contains schemas, LLM interface, and knowledge base.
"""
from models.schemas import (
    UrgencyLevel, SentimentType, EmailCategory, ResponseIntentType, ResolutionStatus,
    CustomerTier, CommunicationStyle, RelationshipHealth,
    CustomerHistory, CustomerRiskScore, BusinessImpactScore,
    ResponseIntent, PlannerOutput,
    HarmfulContentCheckResult, ConversationEntry, CustomerConversationHistory,
    PolicyDocument, CustomerProfile, CustomerInsights, EmailThread, HumanFeedback,
    SelfReflectionResult, PolicyAttribution,
    IncomingEmail, EmailClassification, DraftedResponse,
    ReviewResult, ScheduledEmail, AgentContext,
    KnowledgeBaseEntry, SystemConfig
)
from models.llm_interface import LLMInterface
from models.knowledge_base import KnowledgeBaseManager, initialize_default_knowledge_base

__all__ = [
    'UrgencyLevel', 'SentimentType', 'EmailCategory', 'ResponseIntentType', 'ResolutionStatus',
    'CustomerTier', 'CommunicationStyle', 'RelationshipHealth',
    'CustomerHistory', 'CustomerRiskScore', 'BusinessImpactScore',
    'ResponseIntent', 'PlannerOutput',
    'HarmfulContentCheckResult', 'ConversationEntry', 'CustomerConversationHistory',
    'PolicyDocument', 'CustomerProfile', 'CustomerInsights', 'EmailThread', 'HumanFeedback',
    'SelfReflectionResult', 'PolicyAttribution',
    'IncomingEmail', 'EmailClassification', 'DraftedResponse',
    'ReviewResult', 'ScheduledEmail', 'AgentContext',
    'KnowledgeBaseEntry', 'SystemConfig',
    'LLMInterface',
    'KnowledgeBaseManager', 'initialize_default_knowledge_base'
]
