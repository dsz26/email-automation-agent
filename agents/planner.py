"""
Planner Agent: The Decision Brain - Plans response strategy grounded in policies.
Decides WHAT the response should do, not HOW it should be written.
"""
from models.schemas import (
    IncomingEmail, EmailClassification, AgentContext,
    ResponseIntent, PlannerOutput, BusinessImpactScore,
    CustomerRiskScore, CustomerHistory, SentimentType,
    ResponseIntentType, HarmfulContentCheckResult,
    CustomerConversationHistory
)
from models.llm_interface import LLMInterface
from models.knowledge_base import KnowledgeBaseManager
from typing import Dict, List, Optional, Any
import re
import logging
import json

logger = logging.getLogger(__name__)


class PlannerAgent:
    """
    The Decision Brain - Plans response strategy before drafting.
    
    Key responsibilities:
    1. Select response intent from FIXED list (no invented intents)
    2. Ground decisions in policy documents via RAG
    3. Determine what CAN and CANNOT be promised
    4. Decide if escalation is needed
    5. Provide scheduling hints
    
    DOES NOT:
    - Make promises outside policy
    - Invent timelines or commitments
    - Hallucinate features or capabilities
    """
    
    # Fixed response intents - Planner MUST choose from these
    ALLOWED_INTENTS = [
        ResponseIntentType.ACKNOWLEDGE_AND_INVESTIGATE,
        ResponseIntentType.INFORM_ONLY,
        ResponseIntentType.ESCALATE_TO_TEAM,
        ResponseIntentType.REQUEST_MORE_INFO,
        ResponseIntentType.DENY_POLITELY,
        ResponseIntentType.PROCESS_REFUND,
        ResponseIntentType.TECHNICAL_SUPPORT,
        ResponseIntentType.ACCOUNT_ASSISTANCE,
        ResponseIntentType.BILLING_INQUIRY,
        ResponseIntentType.HARMFUL_CONTENT_REJECT,
    ]
    
    def __init__(self, llm: LLMInterface, kb_manager: KnowledgeBaseManager):
        self.llm = llm
        self.kb_manager = kb_manager
        self.name = "PlannerAgent"
        
        # Keyword lists for deterministic business impact scoring
        self.money_keywords = [
            "charged", "payment", "invoice", "refund", "money", "billing",
            "credit card", "debit", "fee", "cost", "price", "subscription",
            "dollar", "$", "paid", "pay", "transaction", "purchase", "buy",
            "expense", "financial", "account balance", "overcharged"
        ]
        
        self.deadline_keywords = [
            "today", "urgent", "immediately", "asap", "now", "deadline",
            "by end of day", "eod", "before market close", "time-sensitive",
            "right away", "critical", "emergency", "tonight", "this morning",
            "within hours", "time is running out", "can't wait"
        ]
        
        self.escalation_keywords = [
            "legal", "lawyer", "attorney", "sue", "lawsuit", "cancel",
            "cancellation", "unacceptable", "terrible", "worst", "fraud",
            "scam", "report", "bbb", "better business bureau", "complaint",
            "regulatory", "sec", "fcc", "ftc", "consumer protection"
        ]
        
        self.access_outage_keywords = [
            "can't access", "cannot access", "locked out", "login failed",
            "error", "down", "outage", "not working", "broken", "crashed",
            "unavailable", "timeout", "500 error", "401", "403", "404",
            "authentication failed", "password not working", "account blocked"
        ]
    
    def plan(
        self,
        context: AgentContext,
        customer_history_summary: str = "First contact with customer"
    ) -> PlannerOutput:
        """
        Create a grounded plan for the email response.
        
        Args:
            context: Agent context with email and classification
            customer_history_summary: Summary of past interactions
            
        Returns:
            PlannerOutput with response intent and scoring
        """
        email = context.email
        classification = context.classification
        
        if not classification:
            raise ValueError("Email must be classified before planning")
        
        logger.info(f"[PLANNER] Planning response for email {email.email_id}")
        
        # Check for harmful content first
        if context.harmful_content_check and context.harmful_content_check.is_harmful:
            return self._create_harmful_content_plan(email, context.harmful_content_check)
        
        # Step 1: Calculate Business Impact Score (deterministic - no LLM)
        business_impact = self._calculate_business_impact(email)
        logger.info(f"[PLANNER] Business Impact Score: {business_impact.total_impact_score}")
        
        # Step 2: Calculate Customer Risk Score (deterministic)
        customer_risk = self._calculate_customer_risk(email.customer_history)
        logger.info(f"[PLANNER] Customer Risk Score: {customer_risk.total_risk_score}")
        
        # Step 3: Retrieve relevant policies
        relevant_policies = self._get_relevant_policies(email, classification)
        context.relevant_policies = [p['content'] for p in relevant_policies]
        logger.info(f"[PLANNER] Found {len(relevant_policies)} relevant policies")
        
        # Step 4: Decide response intent (grounded in policies)
        response_intent, requires_escalation, escalation_info = self._decide_response_intent(
            email, classification, business_impact, customer_risk,
            relevant_policies, customer_history_summary
        )
        
        # Step 5: Calculate recommended priority
        recommended_priority = self._calculate_recommended_priority(
            classification, business_impact, customer_risk
        )
        
        # Step 6: Determine scheduling hint
        scheduling_hint, suggested_hours = self._determine_scheduling(
            classification, business_impact, requires_escalation
        )
        
        # Step 7: Plan response structure
        response_structure = self._plan_response_structure(
            email, classification, response_intent
        )
        
        # Step 8: Identify special handling
        special_handling = self._identify_special_handling(
            classification, business_impact, customer_risk, requires_escalation
        )
        
        planner_output = PlannerOutput(
            email_id=email.email_id,
            response_intent=response_intent,
            business_impact_score=business_impact,
            customer_risk_score=customer_risk,
            recommended_priority=recommended_priority,
            response_structure=response_structure,
            special_handling_notes=special_handling,
            requires_escalation=requires_escalation,
            escalation_team=escalation_info.get('team') if escalation_info else None,
            escalation_reason=escalation_info.get('reason') if escalation_info else None,
            scheduling_hint=scheduling_hint,
            suggested_response_time_hours=suggested_hours,
            relevant_policies=[p['title'] for p in relevant_policies],
            customer_history_summary=customer_history_summary,
            harmful_content_detected=False
        )
        
        # Update context
        context.planner_output = planner_output
        context.add_to_history(
            f"{self.name}: Planned response - Intent: {response_intent.intent_type.value}, "
            f"Priority: {recommended_priority:.1f}, Escalation: {requires_escalation}"
        )
        
        # Update classification with enhanced scores
        classification.business_impact_score = business_impact
        classification.customer_risk_score = customer_risk
        classification.combined_priority_score = recommended_priority
        
        return planner_output
    
    def _create_harmful_content_plan(
        self,
        email: IncomingEmail,
        harmful_check: HarmfulContentCheckResult
    ) -> PlannerOutput:
        """Create a plan for harmful content rejection."""
        
        response_intent = ResponseIntent(
            intent_type=ResponseIntentType.HARMFUL_CONTENT_REJECT,
            primary_goal="Decline to assist with harmful content while being respectful",
            tone_direction="Calm, professional, non-judgmental",
            key_points_to_address=["Cannot assist with this request", "Suggest legitimate support channels"],
            what_to_avoid=["Lecturing", "Accusatory language", "Detailed explanation of why flagged"],
            empathy_approach="Neutral acknowledgment",
            action_items_planned=["Reject request", "Flag for human review"],
            ownership_statement="This has been flagged for review by our team",
            policy_references=["Harmful content policy"],
            can_promise=["Human review of the message"],
            cannot_promise=["Any assistance with the flagged content"],
            sla_to_cite=None,
            escalation_team="Human Review Team"
        )
        
        return PlannerOutput(
            email_id=email.email_id,
            response_intent=response_intent,
            business_impact_score=BusinessImpactScore(),
            customer_risk_score=CustomerRiskScore(),
            recommended_priority=10.0,
            response_structure={},
            special_handling_notes=["HARMFUL CONTENT DETECTED - Automatic rejection"],
            requires_escalation=True,
            escalation_team="Human Review Team",
            escalation_reason="Harmful content detected",
            scheduling_hint="urgent",
            suggested_response_time_hours=1,
            relevant_policies=[],
            customer_history_summary="",
            harmful_content_detected=True,
            harmful_content_result=harmful_check
        )
    
    def _get_relevant_policies(
        self,
        email: IncomingEmail,
        classification: EmailClassification
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant policy documents via hybrid RAG search."""
        
        # Build search query from email content and classification
        search_query = f"{email.subject} {email.body} {classification.category.value}"
        
        # Use hybrid search for better retrieval
        policies = self.kb_manager.hybrid_search_policies(
            query=search_query,
            n_results=3,
            semantic_weight=0.6,
            keyword_weight=0.4
        )
        
        # Log search quality
        if policies:
            logger.info(
                f"[PLANNER] Hybrid search found {len(policies)} policies. "
                f"Top match: {policies[0]['title']} (score: {policies[0]['combined_score']:.2f})"
            )
        
        return policies
    
    def _decide_response_intent(
        self,
        email: IncomingEmail,
        classification: EmailClassification,
        business_impact: BusinessImpactScore,
        customer_risk: CustomerRiskScore,
        relevant_policies: List[Dict],
        customer_history_summary: str
    ) -> tuple:
        """
        Decide response intent from fixed list, grounded in policies.
        Returns (ResponseIntent, requires_escalation, escalation_info)
        """
        
        # Build policy context
        policy_context = ""
        can_promise_all = []
        cannot_promise_all = []
        escalation_teams = []
        sla_info = []
        
        for policy in relevant_policies:
            policy_context += f"\n[{policy['title']}]\n{policy['content'][:500]}...\n"
            can_promise_all.extend(policy.get('can_promise', []))
            cannot_promise_all.extend(policy.get('cannot_promise', []))
            if policy.get('escalation_team'):
                escalation_teams.append(policy['escalation_team'])
            if policy.get('sla_hours', -1) > 0:
                sla_info.append(f"{policy['title']}: {policy['sla_hours']} hours")
        
        # Create allowed intents list for prompt
        allowed_intents_str = "\n".join([f"- {intent.value}" for intent in self.ALLOWED_INTENTS])
        
        system_prompt = f"""You are a customer service DECISION MAKER (not writer).
Your job is to decide WHAT the response should aim to do, not HOW it should be written.

CRITICAL RULES:
1. You MUST select exactly ONE response_intent from the allowed list
2. You CANNOT invent new intents
3. You CANNOT promise anything not in the policy documents
4. If unsure, choose "escalate_to_team"
5. NEVER promise specific timelines unless they are in the policy

ALLOWED RESPONSE INTENTS:
{allowed_intents_str}

WHAT YOU CAN PROMISE (per policy):
{chr(10).join(can_promise_all) if can_promise_all else 'Nothing specific - follow policy'}

WHAT YOU CANNOT PROMISE:
{chr(10).join(cannot_promise_all) if cannot_promise_all else 'Anything outside policy'}

SLA INFORMATION:
{chr(10).join(sla_info) if sla_info else 'Follow standard response times'}

ESCALATION TEAMS:
{chr(10).join(set(escalation_teams)) if escalation_teams else 'Customer Success Team'}"""

        user_prompt = f"""Decide the response strategy for this email:

EMAIL:
From: {email.sender_name or email.sender}
Subject: {email.subject}
Body: {email.body[:800]}

CLASSIFICATION:
- Category: {classification.category.value}
- Urgency: {classification.urgency.value}
- Sentiment: {classification.sentiment.value}
- Key Issues: {', '.join(classification.key_issues)}

BUSINESS IMPACT: {business_impact.total_impact_score}/10
- {business_impact.impact_summary}

CUSTOMER RISK: {customer_risk.total_risk_score}
- {', '.join(customer_risk.risk_factors) if customer_risk.risk_factors else 'None'}

CUSTOMER HISTORY:
{customer_history_summary}

RELEVANT POLICIES:
{policy_context if policy_context else 'No specific policies found - use general guidelines'}

Based on the above, provide your decision in JSON format:
{{
    "intent_type": "one of the allowed intents",
    "primary_goal": "main objective (grounded in policy)",
    "tone_direction": "appropriate tone",
    "key_points_to_address": ["list of points"],
    "what_to_avoid": ["things to avoid"],
    "empathy_approach": "how to show empathy",
    "action_items_planned": ["only actions allowed by policy"],
    "next_steps_statement": "brief, natural statement about what happens next (DO NOT use 'I will personally' phrases)",
    "requires_escalation": true/false,
    "escalation_team": "team name if escalation needed",
    "escalation_reason": "reason if escalation needed",
    "sla_to_cite": "SLA timeline from policy if applicable"
}}"""

        try:
            result = self.llm.generate_structured_output(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                expected_fields=[
                    "intent_type", "primary_goal", "tone_direction",
                    "key_points_to_address", "what_to_avoid", "empathy_approach",
                    "action_items_planned", "next_steps_statement", "requires_escalation"
                ],
                temperature=0.2
            )
            
            # Validate intent is from allowed list
            intent_str = result.get("intent_type", "acknowledge_and_investigate")
            try:
                intent_type = ResponseIntentType(intent_str)
            except ValueError:
                logger.warning(f"Invalid intent '{intent_str}', defaulting to acknowledge_and_investigate")
                intent_type = ResponseIntentType.ACKNOWLEDGE_AND_INVESTIGATE
            
            response_intent = ResponseIntent(
                intent_type=intent_type,
                primary_goal=result.get("primary_goal", "Address customer inquiry"),
                tone_direction=result.get("tone_direction", "Professional and helpful"),
                key_points_to_address=result.get("key_points_to_address", []),
                what_to_avoid=result.get("what_to_avoid", []),
                empathy_approach=result.get("empathy_approach", ""),
                action_items_planned=result.get("action_items_planned", []),
                ownership_statement=result.get("next_steps_statement", "We'll follow up shortly"),
                policy_references=[p['title'] for p in relevant_policies],
                can_promise=can_promise_all[:5],
                cannot_promise=cannot_promise_all[:5],
                sla_to_cite=result.get("sla_to_cite"),
                escalation_team=result.get("escalation_team")
            )
            
            requires_escalation = result.get("requires_escalation", False)
            escalation_info = None
            if requires_escalation:
                escalation_info = {
                    'team': result.get("escalation_team", "Customer Success Team"),
                    'reason': result.get("escalation_reason", "Requires specialist attention")
                }
            
            return response_intent, requires_escalation, escalation_info
            
        except Exception as e:
            logger.error(f"Failed to decide intent: {e}")
            # Return safe default
            return self._get_default_intent(classification), False, None
    
    def _get_default_intent(self, classification: EmailClassification) -> ResponseIntent:
        """Get safe default intent based on category."""
        intent_map = {
            'support': ResponseIntentType.TECHNICAL_SUPPORT,
            'billing': ResponseIntentType.BILLING_INQUIRY,
            'sales': ResponseIntentType.INFORM_ONLY,
            'complaint': ResponseIntentType.ACKNOWLEDGE_AND_INVESTIGATE,
            'feature_request': ResponseIntentType.ACKNOWLEDGE_AND_INVESTIGATE,
            'general': ResponseIntentType.INFORM_ONLY,
        }
        
        intent_type = intent_map.get(classification.category.value, ResponseIntentType.ACKNOWLEDGE_AND_INVESTIGATE)
        
        return ResponseIntent(
            intent_type=intent_type,
            primary_goal="Address customer inquiry and provide assistance",
            tone_direction="Professional and helpful",
            key_points_to_address=classification.key_issues,
            what_to_avoid=["Making promises outside policy", "Specific timelines without confirmation"],
            empathy_approach="Acknowledge the customer's situation",
            action_items_planned=["Investigate the issue", "Provide relevant information"],
            ownership_statement="We are looking into this for you",
            policy_references=[],
            can_promise=[],
            cannot_promise=[],
            sla_to_cite=None,
            escalation_team=None
        )
    
    def _determine_scheduling(
        self,
        classification: EmailClassification,
        business_impact: BusinessImpactScore,
        requires_escalation: bool
    ) -> tuple:
        """Determine scheduling hint and suggested response time."""
        
        if classification.urgency.value == "critical" or business_impact.total_impact_score >= 8:
            return "urgent", 1
        elif classification.urgency.value == "high" or business_impact.total_impact_score >= 6:
            return "urgent", 4
        elif requires_escalation:
            return "standard", 24
        elif classification.urgency.value == "medium":
            return "standard", 24
        else:
            return "can_wait", 48
    
    def _calculate_business_impact(self, email: IncomingEmail) -> BusinessImpactScore:
        """Calculate deterministic business impact score based on keyword detection."""
        text = f"{email.subject} {email.body}".lower()
        
        impact = BusinessImpactScore()
        
        # Count money mentions (2 points each, max 4 points)
        money_found = []
        for keyword in self.money_keywords:
            if keyword.lower() in text:
                impact.money_mentions += 1
                money_found.append(keyword)
        impact.money_score = min(4.0, impact.money_mentions * 2.0)
        impact.detected_keywords.extend(money_found[:5])
        
        # Count deadline mentions (3 points each, max 6 points)
        deadline_found = []
        for keyword in self.deadline_keywords:
            if keyword.lower() in text:
                impact.deadline_mentions += 1
                deadline_found.append(keyword)
        impact.deadline_score = min(6.0, impact.deadline_mentions * 3.0)
        impact.detected_keywords.extend(deadline_found[:3])
        
        # Count escalation mentions (4 points each, max 8 points)
        escalation_found = []
        for keyword in self.escalation_keywords:
            if keyword.lower() in text:
                impact.escalation_mentions += 1
                escalation_found.append(keyword)
        impact.escalation_score = min(8.0, impact.escalation_mentions * 4.0)
        impact.detected_keywords.extend(escalation_found[:3])
        
        # Count access/outage mentions (3 points each, max 6 points)
        access_found = []
        for keyword in self.access_outage_keywords:
            if keyword.lower() in text:
                impact.access_outage_mentions += 1
                access_found.append(keyword)
        impact.access_outage_score = min(6.0, impact.access_outage_mentions * 3.0)
        impact.detected_keywords.extend(access_found[:3])
        
        impact.calculate_total()
        
        # Generate summary
        summaries = []
        if impact.money_mentions > 0:
            summaries.append(f"Financial impact ({impact.money_mentions} mentions)")
        if impact.deadline_mentions > 0:
            summaries.append(f"Time-sensitive ({impact.deadline_mentions} mentions)")
        if impact.escalation_mentions > 0:
            summaries.append(f"Escalation risk ({impact.escalation_mentions} mentions)")
        if impact.access_outage_mentions > 0:
            summaries.append(f"Access/service issue ({impact.access_outage_mentions} mentions)")
        
        impact.impact_summary = "; ".join(summaries) if summaries else "Standard priority"
        
        return impact
    
    def _calculate_customer_risk(self, customer_history: Optional[CustomerHistory]) -> CustomerRiskScore:
        """Calculate customer risk score based on historical data."""
        risk = CustomerRiskScore()
        
        if customer_history is None:
            return risk
        
        # Repeat complaints: +2 for each
        if customer_history.previous_complaints > 0:
            risk.repeat_complaint_bonus = min(6, customer_history.previous_complaints * 2)
            risk.risk_factors.append(
                f"Repeat complaints (+{risk.repeat_complaint_bonus}): "
                f"{customer_history.previous_complaints} previous complaints"
            )
        
        # Unresolved tickets: +3 for each open ticket
        if customer_history.open_tickets > 0:
            risk.unresolved_ticket_bonus = min(9, customer_history.open_tickets * 3)
            risk.risk_factors.append(
                f"Unresolved tickets (+{risk.unresolved_ticket_bonus}): "
                f"{customer_history.open_tickets} open tickets"
            )
        
        # VIP status: +3
        if customer_history.is_vip:
            risk.vip_bonus = 3
            risk.risk_factors.append("VIP account (+3)")
        
        # SLA breaches: +2 for each
        if customer_history.sla_breaches > 0:
            risk.sla_breach_bonus = min(6, customer_history.sla_breaches * 2)
            risk.risk_factors.append(
                f"SLA breaches (+{risk.sla_breach_bonus}): "
                f"{customer_history.sla_breaches} previous breaches"
            )
        
        risk.calculate_total()
        return risk
    
    def _calculate_recommended_priority(
        self,
        classification: EmailClassification,
        business_impact: BusinessImpactScore,
        customer_risk: CustomerRiskScore
    ) -> float:
        """Calculate recommended priority combining all factors."""
        normalized_risk = min(10.0, customer_risk.total_risk_score * 0.5)
        
        combined = (
            classification.priority_score * 0.4 +
            business_impact.total_impact_score * 0.35 +
            normalized_risk * 0.25
        )
        
        return min(10.0, max(0.0, combined))
    
    def _plan_response_structure(
        self,
        email: IncomingEmail,
        classification: EmailClassification,
        response_intent: ResponseIntent
    ) -> dict:
        """Plan the mandatory response structure."""
        
        return {
            "opening_empathy": {
                "required": True,
                "guidance": response_intent.empathy_approach,
                "sentiment_context": classification.sentiment.value
            },
            "issue_acknowledgement": {
                "required": True,
                "issues_to_acknowledge": classification.key_issues,
                "guidance": "Specifically name each issue the customer raised"
            },
            "action_steps": {
                "required": True,
                "planned_actions": response_intent.action_items_planned,
                "can_promise": response_intent.can_promise,
                "cannot_promise": response_intent.cannot_promise,
                "sla_to_cite": response_intent.sla_to_cite,
                "guidance": "Only promise what is allowed by policy"
            },
            "ownership_statement": {
                "required": True,
                "example": response_intent.ownership_statement,
                "guidance": "Take personal/team responsibility"
            },
            "signature": {
                "required": True,
                "text": "Best regards,\nSupport Bot\nACME SaaS Support Team"
            }
        }
    
    def _identify_special_handling(
        self,
        classification: EmailClassification,
        business_impact: BusinessImpactScore,
        customer_risk: CustomerRiskScore,
        requires_escalation: bool
    ) -> List[str]:
        """Identify any special handling requirements."""
        special_handling = []
        
        if requires_escalation:
            special_handling.append("ESCALATION REQUIRED: Route to appropriate team")
        
        if business_impact.total_impact_score >= 7.0:
            special_handling.append("HIGH BUSINESS IMPACT: Prioritize immediate resolution")
        
        if business_impact.money_mentions > 0:
            special_handling.append("FINANCIAL: Do not promise refunds - escalate to Billing Team")
        
        if business_impact.escalation_mentions > 0:
            special_handling.append("ESCALATION LANGUAGE: Customer may escalate - extra care needed")
        
        if customer_risk.total_risk_score >= 5:
            special_handling.append("AT-RISK CUSTOMER: Extra care needed, consider proactive outreach")
        
        if customer_risk.vip_bonus > 0:
            special_handling.append("VIP CUSTOMER: Prioritize and consider personalized follow-up")
        
        if classification.urgency.value == "critical":
            special_handling.append("CRITICAL: Response needed within 1 hour per SLA")
        
        if classification.sentiment == SentimentType.FRUSTRATED:
            special_handling.append("FRUSTRATED CUSTOMER: Lead with strong empathy, avoid defensiveness")
        
        return special_handling
