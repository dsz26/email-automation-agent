"""
Pydantic models for type safety and validation across the agent system.
"""
from pydantic import BaseModel, Field, EmailStr, field_validator
from typing import Optional, List, Literal
from datetime import datetime
from enum import Enum


class UrgencyLevel(str, Enum):
    """Email urgency classification."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SentimentType(str, Enum):
    """Email sentiment classification."""
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    FRUSTRATED = "frustrated"


class EmailCategory(str, Enum):
    """Email category classification."""
    SUPPORT = "support"
    SALES = "sales"
    BILLING = "billing"
    GENERAL = "general"
    COMPLAINT = "complaint"
    FEATURE_REQUEST = "feature_request"


class ResponseIntentType(str, Enum):
    """
    Fixed response intents - Planner must choose from these only.
    No invented intents allowed.
    """
    ACKNOWLEDGE_AND_INVESTIGATE = "acknowledge_and_investigate"
    INFORM_ONLY = "inform_only"
    ESCALATE_TO_TEAM = "escalate_to_team"
    REQUEST_MORE_INFO = "request_more_info"
    DENY_POLITELY = "deny_politely"
    PROCESS_REFUND = "process_refund"
    TECHNICAL_SUPPORT = "technical_support"
    ACCOUNT_ASSISTANCE = "account_assistance"
    BILLING_INQUIRY = "billing_inquiry"
    HARMFUL_CONTENT_REJECT = "harmful_content_reject"


class ResolutionStatus(str, Enum):
    """Status of issue resolution."""
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    RESOLVED = "resolved"
    ESCALATED = "escalated"
    WAITING_CUSTOMER = "waiting_customer"


class HarmfulContentCheckResult(BaseModel):
    """Result of harmful content check."""
    is_harmful: bool = Field(default=False, description="Whether harmful content was detected")
    harmful_keywords_found: List[str] = Field(default_factory=list, description="List of harmful keywords found")
    requires_human_review: bool = Field(default=False, description="Whether human review is required")
    rejection_reason: str = Field(default="", description="Reason for rejection if harmful")


class ConversationEntry(BaseModel):
    """Single entry in customer conversation history."""
    timestamp: datetime = Field(default_factory=datetime.now)
    email_id: str
    direction: Literal["inbound", "outbound"] = Field(..., description="Whether email was from customer or to customer")
    subject: str
    summary: str = Field(..., description="Brief summary of the email content")
    sentiment: Optional[SentimentType] = None
    category: Optional[EmailCategory] = None
    resolution_status: ResolutionStatus = Field(default=ResolutionStatus.OPEN)
    key_issues: List[str] = Field(default_factory=list)
    action_taken: str = Field(default="", description="What action was taken in response")


class CustomerConversationHistory(BaseModel):
    """
    Complete conversation history for a customer.
    Stored in ChromaDB and retrieved by customer email.
    """
    customer_email: EmailStr = Field(..., description="Customer email address (unique identifier)")
    customer_name: Optional[str] = None
    first_contact: datetime = Field(default_factory=datetime.now)
    last_contact: datetime = Field(default_factory=datetime.now)
    total_interactions: int = Field(default=0)
    
    # Conversation entries
    conversations: List[ConversationEntry] = Field(default_factory=list)
    
    # Aggregated sentiment trends
    sentiment_history: List[SentimentType] = Field(default_factory=list, description="Sentiment trend over time")
    average_sentiment: str = Field(default="neutral", description="Overall sentiment trend")
    
    # Issue tracking
    open_issues: List[str] = Field(default_factory=list, description="Currently open issues")
    resolved_issues: List[str] = Field(default_factory=list, description="Resolved issues")
    
    # Summary
    overall_summary: str = Field(
        default="First contact with customer",
        description="AI-generated summary of all interactions"
    )
    
    # Flags
    is_repeat_customer: bool = Field(default=False)
    escalation_history: int = Field(default=0, description="Number of times escalated")
    satisfaction_trend: str = Field(default="unknown", description="improving/stable/declining/unknown")


class PolicyDocument(BaseModel):
    """Model for policy documents in RAG."""
    doc_id: str
    doc_type: Literal["policy", "service", "faq", "sla", "procedure"] = Field(..., description="Type of document")
    title: str
    content: str
    department: str = Field(default="general", description="Which department this applies to")
    keywords: List[str] = Field(default_factory=list)
    sla_hours: Optional[int] = Field(default=None, description="SLA in hours if applicable")
    can_promise: List[str] = Field(default_factory=list, description="What can be promised based on this policy")
    cannot_promise: List[str] = Field(default_factory=list, description="What cannot be promised")
    escalation_team: Optional[str] = Field(default=None, description="Team to escalate to")
    created_at: datetime = Field(default_factory=datetime.now)


class CustomerTier(str, Enum):
    """Customer tier for personalization."""
    FREE = "free"
    STARTER = "starter"
    PROFESSIONAL = "professional"
    ENTERPRISE = "enterprise"
    VIP = "vip"


class CommunicationStyle(str, Enum):
    """Preferred communication style."""
    FORMAL = "formal"
    FRIENDLY = "friendly"
    TECHNICAL = "technical"
    CONCISE = "concise"


class CustomerProfile(BaseModel):
    """
    Enhanced customer profile for personalization.
    Includes tier, preferences, timezone, and past resolution patterns.
    """
    customer_email: EmailStr
    customer_name: Optional[str] = None
    
    # Tier information
    tier: CustomerTier = Field(default=CustomerTier.FREE, description="Customer subscription tier")
    account_value: float = Field(default=0.0, description="Monthly/annual account value")
    
    # Preferences (learned over time)
    preferred_style: CommunicationStyle = Field(default=CommunicationStyle.FRIENDLY)
    preferred_language: str = Field(default="en", description="ISO language code")
    timezone: Optional[str] = Field(default=None, description="IANA timezone e.g., America/New_York")
    
    # Past resolution patterns
    successful_resolutions: List[str] = Field(default_factory=list, description="What worked before")
    failed_resolutions: List[str] = Field(default_factory=list, description="What didn't work")
    
    # Interaction patterns
    avg_response_time_hours: float = Field(default=24.0, description="How quickly customer typically responds")
    prefers_phone: bool = Field(default=False)
    prefers_email: bool = Field(default=True)
    
    # Special notes
    special_notes: List[str] = Field(default_factory=list, description="Agent notes about customer")
    
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class RelationshipHealth(str, Enum):
    """Customer relationship health status."""
    EXCELLENT = "excellent"      # Happy, engaged, loyal
    HEALTHY = "healthy"          # Generally satisfied
    NEUTRAL = "neutral"          # No strong signals
    AT_RISK = "at_risk"          # Showing signs of dissatisfaction
    CRITICAL = "critical"        # Immediate churn risk


class CustomerInsights(BaseModel):
    """
    Actionable insights derived from customer history.
    Generated by CustomerHistoryAgent, used by Planner and Drafter.
    """
    customer_email: str
    
    # Relationship assessment
    relationship_health: RelationshipHealth = Field(
        default=RelationshipHealth.NEUTRAL,
        description="Overall health of customer relationship"
    )
    sentiment_trend: str = Field(
        default="stable", 
        description="improving, stable, declining"
    )
    churn_risk: str = Field(
        default="low",
        description="low, medium, high"
    )
    
    # Quantitative metrics
    total_interactions: int = Field(default=0)
    interactions_last_30_days: int = Field(default=0)
    negative_interactions_ratio: float = Field(default=0.0, description="Ratio of negative to total interactions")
    avg_resolution_time_hours: float = Field(default=0.0)
    escalation_count: int = Field(default=0)
    open_issues_count: int = Field(default=0)
    
    # Generated insights (list of observations)
    insights: List[str] = Field(
        default_factory=list,
        description="Key observations about this customer"
    )
    
    # Recommended approach
    recommended_approach: str = Field(
        default="standard",
        description="standard, high_touch, executive_escalation, win_back"
    )
    priority_boost: int = Field(
        default=0,
        description="Additional priority points based on relationship (0-5)"
    )
    
    # Specific guidance for response
    talking_points: List[str] = Field(
        default_factory=list,
        description="Specific things to mention in response"
    )
    things_to_avoid: List[str] = Field(
        default_factory=list,
        description="Things to avoid mentioning"
    )
    tone_guidance: str = Field(
        default="professional and helpful",
        description="Specific tone recommendation"
    )
    
    # Context from history
    last_issue_summary: str = Field(default="", description="Summary of their last issue")
    unresolved_issues: List[str] = Field(default_factory=list)
    positive_history_notes: List[str] = Field(default_factory=list, description="Good things to reference")


class EmailThread(BaseModel):
    """Represents an email conversation thread."""
    thread_id: str = Field(..., description="Unique thread identifier")
    subject_root: str = Field(..., description="Original subject without RE:/FW:")
    customer_email: EmailStr
    
    # Thread emails in order
    email_ids: List[str] = Field(default_factory=list, description="Email IDs in this thread")
    
    # Thread state
    started_at: datetime = Field(default_factory=datetime.now)
    last_activity: datetime = Field(default_factory=datetime.now)
    status: ResolutionStatus = Field(default=ResolutionStatus.OPEN)
    
    # Context from thread
    original_issue: str = Field(default="", description="What the thread is about")
    current_state: str = Field(default="", description="Where we are in resolving")
    pending_actions: List[str] = Field(default_factory=list, description="What we're waiting on")
    
    # Thread summary
    summary: str = Field(default="", description="AI-generated thread summary")


class HumanFeedback(BaseModel):
    """Human feedback on a response for learning."""
    feedback_id: str
    email_id: str
    response_id: str
    
    # Feedback type
    feedback_type: Literal["approved", "edited", "rejected"] = Field(...)
    
    # What was changed (if edited)
    original_response: str = Field(default="")
    edited_response: Optional[str] = Field(default=None)
    
    # Feedback details
    feedback_notes: str = Field(default="", description="Human reviewer notes")
    issues_identified: List[str] = Field(default_factory=list)
    
    # Learning signals
    tone_correction: Optional[str] = Field(default=None, description="How tone should change")
    content_correction: Optional[str] = Field(default=None, description="What content was wrong")
    policy_violation: Optional[str] = Field(default=None, description="Which policy was violated")
    
    # Metadata
    reviewer_id: Optional[str] = Field(default=None)
    reviewed_at: datetime = Field(default_factory=datetime.now)


class SelfReflectionResult(BaseModel):
    """Result of agent self-reflection before finalizing response."""
    reflection_id: str
    email_id: str
    
    # Reflection questions answered
    addresses_all_issues: bool = Field(default=False, description="Does response address all customer issues?")
    tone_matches_situation: bool = Field(default=False, description="Is tone appropriate?")
    promises_are_grounded: bool = Field(default=False, description="Are all promises backed by policy?")
    no_hallucinations: bool = Field(default=False, description="No made-up information?")
    personalization_applied: bool = Field(default=False, description="Customer profile considered?")
    thread_context_used: bool = Field(default=False, description="Previous conversation considered?")
    
    # Issues found during reflection
    issues_found: List[str] = Field(default_factory=list)
    suggested_improvements: List[str] = Field(default_factory=list)
    
    # Confidence
    confidence_before: float = Field(default=0.0)
    confidence_after: float = Field(default=0.0)
    
    # Did reflection change the response?
    response_modified: bool = Field(default=False)
    modification_summary: str = Field(default="")


class PolicyAttribution(BaseModel):
    """Attribution of response content to specific policies."""
    policy_id: str
    policy_title: str
    quoted_content: str = Field(..., description="What was quoted/paraphrased from policy")
    used_for: str = Field(..., description="What part of response this supports")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class CustomerHistory(BaseModel):
    """Model for customer historical data."""
    customer_id: Optional[str] = None
    previous_complaints: int = Field(default=0, description="Number of previous complaints")
    open_tickets: int = Field(default=0, description="Number of open/unresolved tickets")
    sla_breaches: int = Field(default=0, description="Number of SLA breaches")
    is_vip: bool = Field(default=False, description="Whether customer is VIP")
    account_tenure_months: int = Field(default=0, description="How long customer has been with us")
    total_spend: float = Field(default=0.0, description="Total customer spend")


class CustomerRiskScore(BaseModel):
    """Model for customer risk assessment based on history."""
    base_score: int = Field(default=0, description="Base risk score")
    repeat_complaint_bonus: int = Field(default=0, description="+2 for repeat complaints")
    unresolved_ticket_bonus: int = Field(default=0, description="+3 for unresolved tickets")
    vip_bonus: int = Field(default=0, description="+3 for VIP accounts")
    sla_breach_bonus: int = Field(default=0, description="+2 for SLA breaches")
    total_risk_score: int = Field(default=0, description="Total risk score")
    risk_factors: List[str] = Field(default_factory=list, description="List of risk factors")
    
    def calculate_total(self) -> int:
        """Calculate total risk score."""
        self.total_risk_score = (
            self.base_score +
            self.repeat_complaint_bonus +
            self.unresolved_ticket_bonus +
            self.vip_bonus +
            self.sla_breach_bonus
        )
        return self.total_risk_score


class BusinessImpactScore(BaseModel):
    """
    Deterministic business impact scoring that cannot be hallucinated.
    Based on keyword detection in the email content.
    """
    money_mentions: int = Field(default=0, description="Count of money-related keywords")
    deadline_mentions: int = Field(default=0, description="Count of deadline-related keywords")
    escalation_mentions: int = Field(default=0, description="Count of escalation keywords")
    access_outage_mentions: int = Field(default=0, description="Count of access/outage keywords")
    
    money_score: float = Field(default=0.0, description="Score from money mentions (2 pts each)")
    deadline_score: float = Field(default=0.0, description="Score from deadline mentions (3 pts each)")
    escalation_score: float = Field(default=0.0, description="Score from escalation mentions (4 pts each)")
    access_outage_score: float = Field(default=0.0, description="Score from access/outage mentions (3 pts each)")
    
    total_impact_score: float = Field(default=0.0, description="Total business impact score (0-10)")
    detected_keywords: List[str] = Field(default_factory=list, description="Keywords that were detected")
    impact_summary: str = Field(default="", description="Summary of business impact")
    
    def calculate_total(self) -> float:
        """Calculate total impact score, capped at 10."""
        raw_score = (
            self.money_score +
            self.deadline_score +
            self.escalation_score +
            self.access_outage_score
        )
        self.total_impact_score = min(10.0, raw_score)
        return self.total_impact_score


class ResponseIntent(BaseModel):
    """Model for response intent - must use fixed ResponseIntentType."""
    intent_type: ResponseIntentType = Field(..., description="Fixed intent type from allowed list")
    primary_goal: str = Field(..., description="Main goal of the response")
    tone_direction: str = Field(..., description="Intended tone")
    key_points_to_address: List[str] = Field(default_factory=list, description="Must-address points")
    what_to_avoid: List[str] = Field(default_factory=list, description="Things to avoid in response")
    empathy_approach: str = Field(default="", description="How to show empathy")
    action_items_planned: List[str] = Field(default_factory=list, description="Planned action items")
    ownership_statement: str = Field(default="", description="How to take ownership")
    
    # New grounding fields
    policy_references: List[str] = Field(default_factory=list, description="Policy documents referenced")
    can_promise: List[str] = Field(default_factory=list, description="What can be promised per policy")
    cannot_promise: List[str] = Field(default_factory=list, description="What cannot be promised")
    sla_to_cite: Optional[str] = Field(default=None, description="SLA to cite in response")
    escalation_team: Optional[str] = Field(default=None, description="Team to escalate to if needed")


class PlannerOutput(BaseModel):
    """Output from the Planner Agent - the Decision Brain."""
    email_id: str
    response_intent: ResponseIntent
    business_impact_score: BusinessImpactScore
    customer_risk_score: CustomerRiskScore
    recommended_priority: float = Field(..., ge=0.0, le=10.0, description="Recommended priority based on all factors")
    response_structure: dict = Field(default_factory=dict, description="Planned response structure")
    special_handling_notes: List[str] = Field(default_factory=list, description="Special handling requirements")
    planned_at: datetime = Field(default_factory=datetime.now)
    
    # New decision fields
    requires_escalation: bool = Field(default=False, description="Whether escalation is needed")
    escalation_team: Optional[str] = Field(default=None, description="Team to escalate to")
    escalation_reason: Optional[str] = Field(default=None, description="Reason for escalation")
    
    # Scheduling hints
    scheduling_hint: str = Field(default="standard", description="urgent/standard/can_wait")
    suggested_response_time_hours: int = Field(default=24, description="Suggested response time in hours")
    
    # Grounding information
    relevant_policies: List[str] = Field(default_factory=list, description="Relevant policy documents")
    customer_history_summary: str = Field(default="First contact with customer", description="Summary of past interactions")
    
    # Harmful content flag
    harmful_content_detected: bool = Field(default=False)
    harmful_content_result: Optional[HarmfulContentCheckResult] = Field(default=None)


class IncomingEmail(BaseModel):
    """Model for incoming customer emails."""
    email_id: str = Field(..., description="Unique email identifier")
    sender: EmailStr = Field(..., description="Sender email address")
    sender_name: Optional[str] = Field(None, description="Sender's name")
    subject: str = Field(..., description="Email subject")
    body: str = Field(..., min_length=1, description="Email body content")
    received_at: datetime = Field(default_factory=datetime.now)
    customer_history: Optional[CustomerHistory] = Field(default=None, description="Customer historical data")
    
    # NEW: Thread detection fields
    in_reply_to: Optional[str] = Field(default=None, description="Message-ID this is replying to")
    references: List[str] = Field(default_factory=list, description="Message-ID references chain")
    thread_id: Optional[str] = Field(default=None, description="Detected thread ID")
    is_reply: bool = Field(default=False, description="Whether this is a reply to previous email")
    
    # NEW: Customer profile reference
    customer_profile: Optional[CustomerProfile] = Field(default=None, description="Enhanced customer profile")
    
    @field_validator('body')
    @classmethod
    def validate_body(cls, v: str) -> str:
        """Ensure email body is not empty or just whitespace."""
        if not v.strip():
            raise ValueError("Email body cannot be empty")
        return v.strip()


class EmailClassification(BaseModel):
    """Model for email classification results."""
    email_id: str
    urgency: UrgencyLevel = Field(..., description="Urgency level of the email")
    sentiment: SentimentType = Field(..., description="Sentiment of the email")
    category: EmailCategory = Field(..., description="Category of the email")
    priority_score: float = Field(..., ge=0.0, le=10.0, description="Overall priority score (0-10)")
    key_issues: List[str] = Field(default_factory=list, description="Key issues identified")
    requires_human_review: bool = Field(default=False, description="Whether human review is needed")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Classification confidence")
    reasoning: str = Field(..., description="Reasoning behind the classification")
    
    # New fields for enhanced scoring
    business_impact_score: Optional[BusinessImpactScore] = Field(default=None)
    customer_risk_score: Optional[CustomerRiskScore] = Field(default=None)
    combined_priority_score: float = Field(default=0.0, description="Combined priority from all factors")


class DraftedResponse(BaseModel):
    """Model for drafted email responses."""
    email_id: str
    response_body: str = Field(..., min_length=10, description="Drafted response content")
    tone: str = Field(..., description="Tone of the response")
    includes_apology: bool = Field(default=False)
    includes_action_items: bool = Field(default=False)
    action_items: List[str] = Field(default_factory=list)
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    drafted_at: datetime = Field(default_factory=datetime.now)
    
    # Structure validation
    has_opening_empathy: bool = Field(default=False)
    has_issue_acknowledgement: bool = Field(default=False)
    has_action_steps: bool = Field(default=False)
    has_ownership_statement: bool = Field(default=False)
    has_proper_closing: bool = Field(default=False)
    
    # NEW: Policy attributions for transparency
    policy_attributions: List[PolicyAttribution] = Field(
        default_factory=list,
        description="Which policies were used and where"
    )
    
    # NEW: Self-reflection result
    self_reflection: Optional[SelfReflectionResult] = Field(
        default=None,
        description="Result of agent self-reflection"
    )
    
    # NEW: Personalization applied
    personalization_notes: List[str] = Field(
        default_factory=list,
        description="How response was personalized for this customer"
    )
    
    @field_validator('response_body')
    @classmethod
    def validate_response(cls, v: str) -> str:
        """Ensure response is meaningful."""
        if len(v.strip()) < 10:
            raise ValueError("Response must be at least 10 characters")
        return v.strip()


class ReviewResult(BaseModel):
    email_id: str
    approved: bool
    quality_score: float

    issues_found: List[str] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)

    rewrite_plan: List[str] = Field(
        default_factory=list,
        description="Rewrite instructions generated in first review"
    )

    rewrite_applied: Optional[bool] = Field(
        default=None,
        description="Whether the rewrite_plan was correctly applied"
    )

    hallucination_check: bool
    tone_appropriate: bool
    reasoning: str
    
    # New field for iteration tracking
    iteration: int = Field(default=0, description="Current review iteration")
    original_review_instructions: List[str] = Field(
        default_factory=list,
        description="Original review instructions from first review"
    )


class ScheduledEmail(BaseModel):
    """Model for scheduled email responses."""
    email_id: str
    original_email: IncomingEmail
    classification: EmailClassification
    drafted_response: DraftedResponse
    review_result: ReviewResult
    scheduled_time: datetime = Field(..., description="When to send the response")
    status: Literal["pending", "approved", "rejected", "sent"] = Field(default="pending")
    created_at: datetime = Field(default_factory=datetime.now)
    
    # New field for planner output
    planner_output: Optional[PlannerOutput] = Field(default=None)


class AgentContext(BaseModel):
    email: IncomingEmail
    classification: Optional[EmailClassification] = None
    drafted_response: Optional[DraftedResponse] = None
    review_result: Optional[ReviewResult] = None
    knowledge_base_context: List[str] = Field(default_factory=list)
    processing_history: List[str] = Field(default_factory=list)
    draft_iteration: int = 0
    
    # Planner fields
    planner_output: Optional[PlannerOutput] = Field(default=None)
    original_review_instructions: List[str] = Field(
        default_factory=list,
        description="Stored original review instructions for iteration loop"
    )
    max_iterations: int = Field(default=3, description="Maximum review iterations")
    
    # Customer conversation history
    customer_conversation_history: Optional[CustomerConversationHistory] = Field(
        default=None,
        description="Past conversation history with this customer"
    )
    
    # Policy context
    relevant_policies: List[str] = Field(default_factory=list, description="Relevant policy excerpts")
    
    # Harmful content check result
    harmful_content_check: Optional[HarmfulContentCheckResult] = Field(default=None)
    
    # NEW: Customer profile for personalization
    customer_profile: Optional[CustomerProfile] = Field(
        default=None,
        description="Enhanced customer profile"
    )
    
    # NEW: Email thread context
    email_thread: Optional[EmailThread] = Field(
        default=None,
        description="Thread this email belongs to"
    )
    
    # NEW: Policy attributions used
    policy_attributions: List[PolicyAttribution] = Field(
        default_factory=list,
        description="Policies used in response"
    )
    
    # NEW: Self-reflection results
    self_reflection: Optional[SelfReflectionResult] = Field(
        default=None,
        description="Agent self-reflection result"
    )
    
    # NEW: Customer insights for response guidance
    customer_insights: Optional[CustomerInsights] = Field(
        default=None,
        description="Actionable insights about customer relationship"
    )

    def add_to_history(self, step: str):
        """Add a processing step to history."""
        self.processing_history.append(f"{datetime.now().isoformat()}: {step}")


class KnowledgeBaseEntry(BaseModel):
    """Model for knowledge base entries."""
    entry_id: str
    category: EmailCategory
    question: str
    answer: str
    keywords: List[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=datetime.now)


class SystemConfig(BaseModel):
    """System configuration model."""
    openai_api_key: str
    model_name: str = "gpt-4-turbo-preview"
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1000, ge=100, le=4000)
    enable_rag: bool = True
    human_review_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    max_review_iterations: int = Field(default=3, description="Maximum review loop iterations")
    min_quality_score: float = Field(default=7.0, description="Minimum quality score for approval")
    
    model_config = {
        "frozen": True,  # Make config immutable
        "protected_namespaces": ()  # Allow 'model_' prefix in field names
    }
