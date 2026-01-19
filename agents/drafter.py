"""
Drafting Agent: Generates personalized email responses using RAG.
Integrates with Planner Agent for structured, intent-driven responses.
Grounded in policy documents - only promises what is allowed.
"""
from models.schemas import (
    EmailClassification, DraftedResponse, AgentContext, SentimentType,
    PlannerOutput, ResponseIntent, ResponseIntentType
)
from models.llm_interface import LLMInterface
from models.knowledge_base import KnowledgeBaseManager
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)

# Standard email signature
EMAIL_SIGNATURE = """
Best regards,
Support Bot
ACME SaaS Support Team"""


class DraftingAgent:
    """
    Agent responsible for drafting personalized email responses.
    Uses RAG to incorporate company knowledge and policies.
    Integrates with Planner for structured, intent-driven responses.
    
    GROUNDING RULES:
    - Only promise what Planner says can be promised
    - Cite SLAs from policy documents
    - Never invent timelines or commitments
    """
    
    def __init__(self, llm: LLMInterface, kb_manager: Optional[KnowledgeBaseManager] = None):
        self.llm = llm
        self.kb_manager = kb_manager
        self.name = "DraftingAgent"
        self.email_signature = EMAIL_SIGNATURE
    
    def draft_response(self, context: AgentContext) -> DraftedResponse:
        """
        Draft a personalized email response based on planner output.
        
        Args:
            context: Agent context with email, classification, and planner output
            
        Returns:
            DraftedResponse with the generated email
        """
        email = context.email
        classification = context.classification
        planner_output = context.planner_output
        
        if not classification:
            raise ValueError("Email must be classified before drafting response")
        
        # Retrieve relevant context from knowledge base
        kb_context = []
        if self.kb_manager and self.kb_manager.get_count() > 0:
            kb_context = self.kb_manager.search_relevant_context(
                query=f"{email.subject} {email.body}",
                category=classification.category,
                n_results=3
            )
            context.knowledge_base_context = kb_context
        
        # Build context-aware system prompt with mandatory structure
        system_prompt = self._build_system_prompt(classification, kb_context, planner_output)
        
        # Build user prompt with all relevant information
        user_prompt = self._build_user_prompt(email, classification, planner_output)
        
        # Generate response
        result = self.llm.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            expected_fields=[
                "response_body", "tone", "includes_apology",
                "includes_action_items", "action_items", "confidence_score",
                "has_opening_empathy", "has_issue_acknowledgement",
                "has_action_steps", "has_ownership_statement", "has_proper_closing"
            ],
            temperature=0.5  # Moderate temperature for natural but consistent responses
        )
        
        # Create drafted response
        drafted = DraftedResponse(
            email_id=email.email_id,
            response_body=result["response_body"],
            tone=result["tone"],
            includes_apology=result["includes_apology"],
            includes_action_items=result["includes_action_items"],
            action_items=result.get("action_items", []),
            confidence_score=float(result["confidence_score"]),
            has_opening_empathy=result.get("has_opening_empathy", False),
            has_issue_acknowledgement=result.get("has_issue_acknowledgement", False),
            has_action_steps=result.get("has_action_steps", False),
            has_ownership_statement=result.get("has_ownership_statement", False),
            has_proper_closing=result.get("has_proper_closing", False)
        )
        
        # Update context
        context.drafted_response = drafted
        context.add_to_history(f"{self.name}: Drafted {drafted.tone} response ({len(drafted.response_body)} chars)")
        
        return drafted
    
    def _build_system_prompt(
        self,
        classification: EmailClassification,
        kb_context: List[str],
        planner_output: Optional[PlannerOutput]
    ) -> str:
        """Build comprehensive system prompt for drafting with mandatory structure and policy grounding."""
        
        prompt = """You are a professional customer service email response writer for ACME SaaS.
Your goal is to draft helpful, empathetic, and ACCURATE responses that are GROUNDED in policy.

═══════════════════════════════════════════════════════════════════════════════
CRITICAL RULES - VIOLATIONS WILL CAUSE REJECTION
═══════════════════════════════════════════════════════════════════════════════

1. POLICY GROUNDING (MOST IMPORTANT):
   - You can ONLY promise what is listed in "WHAT YOU CAN PROMISE"
   - You CANNOT promise anything in "WHAT YOU CANNOT PROMISE"
   - If an SLA is provided, cite the specific timeframe
   - If you need to escalate, name the specific team
   - NEVER invent policies, timelines, or commitments

2. HONESTY & CLARITY:
   - If you CANNOT do something, say so CLEARLY and explain WHY
   - NEVER use vague phrases like "we'll see", "soon", "shortly", "in due time"
   - Be SPECIFIC about timelines or say "I cannot commit to a specific timeline"
   - If information is unavailable, say "I don't have that information"

3. ████████████████████████████████████████████████████████████████████████████
   █ CRITICAL RULE - ABSOLUTELY NO PLACEHOLDER TEXT - VIOLATION = FAILURE █
   ████████████████████████████████████████████████████████████████████████████
   
   You MUST NOT include ANY of the following patterns in your response:
   
   FORBIDDEN PATTERNS (will cause response rejection):
   • [insert anything]    • [link]           • [URL]
   • [date]               • [year]           • [name]
   • [email]              • [phone]          • [number]
   • [time]               • [amount]         • [your ...]
   • [our ...]            • [specific ...]   • [... here]
   • <insert ...>         • {insert ...}     • XXX
   • TBD                  • TBA              • [company]
   • [product]            • [feature]        • [founding year]
   • [price]              • [address]        • [city]
   
   WHAT TO DO INSTEAD:
   • If you don't know a specific date → Don't mention dates at all
   • If you don't know a link → Say "please visit our website" without a URL
   • If you don't know founding year → Don't mention when company was founded
   • If you don't have specific info → Simply OMIT that entire sentence
   
   EXAMPLES:
   ✗ BAD: "We've been helping customers since [insert founding year]"
   ✓ GOOD: "We've been helping customers for many years" OR just omit this sentence
   
   ✗ BAD: "Visit our support page at [link]"  
   ✓ GOOD: "Visit our support page on our website" OR just omit the link reference
   
   ✗ BAD: "Your refund of [amount] will arrive by [date]"
   ✓ GOOD: "Your refund will be processed according to our standard timeline"
   
   REMEMBER: It is ALWAYS better to omit information than to use a placeholder.
   
   ████████████████████████████████████████████████████████████████████████████

4. NO HALLUCINATIONS:
   - NEVER make up specific features, products, or services
   - NEVER promise specific refunds or compensation (escalate to Billing Team)
   - NEVER provide exact timelines unless specified in policy
   - For unknown topics: "I'll need to check with our team and follow up"

5. RESPONSE LENGTH & STRUCTURE (ADAPT TO EMAIL TYPE):

   ┌─────────────────────────────────────────────────────────────────────────┐
   │ IMPORTANT: Response length should match the complexity of the issue.   │
   │ Simple questions = Short answers. Complex complaints = Full structure. │
   └─────────────────────────────────────────────────────────────────────────┘

   FOR SIMPLE QUESTIONS (how-to, feature inquiries, general info):
   ─────────────────────────────────────────────────────────────────
   Keep it SHORT (3-5 sentences max). Structure:
   1. Brief friendly greeting
   2. Direct answer to their question
   3. Offer to help further + signature
   
   Example:
   "Hi [Name],
   
   To change your password, go to Settings > Security > Change Password.
   
   Let me know if you need anything else!
   
   Best regards,
   Support Bot"

   FOR COMPLAINTS / COMPLEX ISSUES (billing, outages, frustrated customers):
   ─────────────────────────────────────────────────────────────────────────
   Use full structure (but still be concise within each section):
   1. Opening empathy (1-2 sentences)
   2. Issue acknowledgement (1-2 sentences) 
   3. Action/next steps (2-3 sentences)
   4. Brief reassurance (1 sentence)
   5. Signature

   FOR POSITIVE FEEDBACK / FEATURE REQUESTS:
   ─────────────────────────────────────────────────────────────────────────
   Keep it warm but brief:
   1. Thank them genuinely
   2. Acknowledge their feedback/suggestion
   3. Brief note on what happens next (if applicable)
   4. Signature

   GENERAL RULES FOR ALL RESPONSES:
   • NO filler phrases ("I hope this email finds you well", "Thank you for reaching out")
   • NO unnecessary repetition
   • Get to the point quickly
   • One idea per sentence
   • Total response: 50-150 words for simple, 150-250 words for complex

═══════════════════════════════════════════════════════════════════════════════
"""
        
        # Add planner guidance if available (with grounding)
        if planner_output:
            intent = planner_output.response_intent
            prompt += f"""
RESPONSE INTENT FROM PLANNER (FOLLOW EXACTLY):
─────────────────────────────────────────────────
Intent Type: {intent.intent_type.value}
Primary Goal: {intent.primary_goal}
Tone Direction: {intent.tone_direction}
Empathy Approach: {intent.empathy_approach}
Next Steps Statement: {intent.ownership_statement}

Key Points to Address:
{chr(10).join(f'• {point}' for point in intent.key_points_to_address)}

Things to AVOID:
{chr(10).join(f'✗ {avoid}' for avoid in intent.what_to_avoid)}

Planned Action Items:
{chr(10).join(f'→ {action}' for action in intent.action_items_planned)}

WHAT YOU CAN PROMISE (per policy):
{chr(10).join(f'✓ {promise}' for promise in intent.can_promise) if intent.can_promise else '• General assistance and information only'}

WHAT YOU CANNOT PROMISE:
{chr(10).join(f'✗ {no_promise}' for no_promise in intent.cannot_promise) if intent.cannot_promise else '• Anything requiring manager approval'}

SLA TO CITE: {intent.sla_to_cite if intent.sla_to_cite else 'Standard response times apply'}

ESCALATION TEAM: {intent.escalation_team if intent.escalation_team else 'N/A - Handle directly'}

Policy References: {', '.join(intent.policy_references) if intent.policy_references else 'General guidelines'}
─────────────────────────────────────────────────
"""
            # Add special handling notes
            if planner_output.special_handling_notes:
                prompt += "\n⚠️ SPECIAL HANDLING REQUIRED:\n"
                for note in planner_output.special_handling_notes:
                    prompt += f"  • {note}\n"
            
            # Add customer history context
            if planner_output.customer_history_summary:
                prompt += f"\n📋 CUSTOMER HISTORY:\n{planner_output.customer_history_summary}\n"
        
        # Add knowledge base context if available
        if kb_context:
            prompt += "\n\nKNOWLEDGE BASE INFORMATION (use ONLY this for factual claims):\n"
            prompt += "─" * 40 + "\n"
            for i, ctx in enumerate(kb_context, 1):
                prompt += f"{i}. {ctx}\n"
            prompt += "─" * 40 + "\n"
            prompt += "\nUse this information to provide accurate answers. If the knowledge base doesn't cover the question, acknowledge this honestly.\n"
        
        # Add urgency-specific guidance
        if classification.urgency.value in ["critical", "high"]:
            prompt += "\n⚡ HIGH PRIORITY: Express understanding of urgency. Provide clear, immediate next steps.\n"
        
        # Add sentiment-specific guidance
        if classification.sentiment in [SentimentType.FRUSTRATED, SentimentType.NEGATIVE]:
            prompt += "\n💢 UNHAPPY CUSTOMER: Lead with strong empathy. Apologize sincerely before providing solutions. Avoid defensive language.\n"
        
        return prompt
    
    def _build_user_prompt(
        self,
        email,
        classification: EmailClassification,
        planner_output: Optional[PlannerOutput]
    ) -> str:
        """Build user prompt with email details and structure requirements."""
        
        sender_name = email.sender_name or "Valued Customer"
        
        prompt = f"""Draft a response to this customer email following the MANDATORY STRUCTURE:

═══════════════════════════════════════════════════════════════════════════════
CUSTOMER EMAIL
═══════════════════════════════════════════════════════════════════════════════
Customer: {sender_name} ({email.sender})
Subject: {email.subject}

Body:
{email.body}

═══════════════════════════════════════════════════════════════════════════════
CLASSIFICATION
═══════════════════════════════════════════════════════════════════════════════
- Category: {classification.category.value}
- Urgency: {classification.urgency.value}
- Sentiment: {classification.sentiment.value}
- Key Issues: {', '.join(classification.key_issues)}
"""

        if planner_output:
            prompt += f"""
═══════════════════════════════════════════════════════════════════════════════
BUSINESS CONTEXT
═══════════════════════════════════════════════════════════════════════════════
- Business Impact Score: {planner_output.business_impact_score.total_impact_score}/10
- Impact Summary: {planner_output.business_impact_score.impact_summary}
- Customer Risk Score: {planner_output.customer_risk_score.total_risk_score}
- Risk Factors: {', '.join(planner_output.customer_risk_score.risk_factors) if planner_output.customer_risk_score.risk_factors else 'None'}
"""

        prompt += f"""
═══════════════════════════════════════════════════════════════════════════════
RESPONSE REQUIREMENTS
═══════════════════════════════════════════════════════════════════════════════
"""
        # Add response type guidance based on category and sentiment
        is_complex = (
            classification.category.value in ['complaint', 'billing'] or
            classification.sentiment in [SentimentType.FRUSTRATED, SentimentType.NEGATIVE] or
            classification.urgency.value in ['critical', 'high']
        )
        
        is_simple = (
            classification.category.value in ['general', 'support', 'feature_request'] and
            classification.sentiment in [SentimentType.NEUTRAL, SentimentType.POSITIVE] and
            classification.urgency.value in ['low', 'medium']
        )
        
        if is_simple and not is_complex:
            prompt += """
RESPONSE TYPE: SHORT & DIRECT (this is a simple inquiry)
• Keep response to 50-100 words
• Brief greeting, direct answer, offer to help further, signature
• NO lengthy empathy statements needed
• Get straight to the point
"""
        elif classification.sentiment == SentimentType.POSITIVE:
            prompt += """
RESPONSE TYPE: WARM & BRIEF (this is positive feedback)
• Keep response to 75-125 words  
• Thank them genuinely, acknowledge their feedback, brief next step if any
• Match their positive energy
"""
        else:
            prompt += """
RESPONSE TYPE: FULL STRUCTURE (this is a complex/sensitive issue)
• Keep response to 150-250 words
• Include empathy, acknowledgement, action steps, reassurance
• Be thorough but still concise - no filler phrases
"""

        prompt += """
Respond in JSON format with:
- response_body: the full email response text
- tone: description of the tone used
- includes_apology: boolean
- includes_action_items: boolean
- action_items: list of specific action items mentioned
- confidence_score: float 0-1 (your confidence this response is appropriate)
- has_opening_empathy: boolean (did you include opening empathy?)
- has_issue_acknowledgement: boolean (did you acknowledge all issues?)
- has_action_steps: boolean (did you provide action steps?)
- has_ownership_statement: boolean (did you include ownership?)
- has_proper_closing: boolean (did you include proper closing?)"""

        return prompt
    
    def refine_response(
        self,
        original_response: str,
        feedback: str,
        planner_output: Optional[PlannerOutput] = None
    ) -> str:
        """
        Refine a drafted response based on feedback.
        
        Args:
            original_response: The original drafted response
            feedback: Feedback on what to improve
            planner_output: Original planner output for context
            
        Returns:
            Refined response text
        """
        system_prompt = """You are an expert email editor.

Your task is NOT to paraphrase.
Your task is to FIX the issues explicitly listed.

═══════════════════════════════════════════════════════════════════════════════
EDITING RULES
═══════════════════════════════════════════════════════════════════════════════

1. Follow rewrite instructions EXACTLY
2. Change structure if required
3. Improve clarity and completeness
4. DO NOT preserve flawed wording
5. Maintain the MANDATORY 5-SECTION STRUCTURE:
   - Opening empathy
   - Issue acknowledgement
   - Action/next steps
   - Ownership statement
   - Closing

6. HONESTY REQUIREMENTS:
   - If something cannot be done, say so clearly
   - No vague phrases like "soon", "shortly", "we'll see"
   - Be specific or acknowledge you cannot be specific

═══════════════════════════════════════════════════════════════════════════════
"""

        planner_context = ""
        if planner_output:
            planner_context = f"""
ORIGINAL INTENT FROM PLANNER:
- Primary Goal: {planner_output.response_intent.primary_goal}
- Tone: {planner_output.response_intent.tone_direction}
- Key Points: {', '.join(planner_output.response_intent.key_points_to_address)}
- Things to Avoid: {', '.join(planner_output.response_intent.what_to_avoid)}
"""

        user_prompt = f"""Original Response:
{original_response}
{planner_context}
═══════════════════════════════════════════════════════════════════════════════
FEEDBACK / REWRITE INSTRUCTIONS
═══════════════════════════════════════════════════════════════════════════════
{feedback}

═══════════════════════════════════════════════════════════════════════════════
REQUIREMENTS
═══════════════════════════════════════════════════════════════════════════════
Provide an improved version that:
1. Addresses ALL feedback points
2. Maintains the 5-section structure
3. Does NOT reuse flawed phrasing from the original
4. Rewrites from scratch while preserving intent

Return ONLY the rewritten email text, no explanations."""

        refined = self.llm.generate_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.1
        )
        
        return refined

    def rewrite_with_feedback(
        self,
        context: AgentContext,
        review_feedback
    ) -> DraftedResponse:
        """
        Convert reviewer feedback into a refined DraftedResponse
        and update agent context.
        Uses the ORIGINAL review instructions stored in context.
        """
        original_text = context.drafted_response.response_body
        
        # Use original review instructions if available, otherwise use current
        rewrite_plan = context.original_review_instructions if context.original_review_instructions else context.review_result.rewrite_plan

        logger.info(
            f"[DRAFT DEBUG] Iteration {context.draft_iteration + 1}: Applying rewrite plan: {rewrite_plan}"
        )
        
        feedback_text = f"""
═══════════════════════════════════════════════════════════════════════════════
MANDATORY REWRITE INSTRUCTIONS (from original review)
═══════════════════════════════════════════════════════════════════════════════
You MUST apply the following rewrite instructions EXACTLY:

{chr(10).join(f"• {step}" for step in rewrite_plan)}

═══════════════════════════════════════════════════════════════════════════════
STRUCTURAL REQUIREMENTS
═══════════════════════════════════════════════════════════════════════════════
The rewritten response MUST contain ALL 5 sections:
1. Opening empathy
2. Issue acknowledgement
3. Action/next steps
4. Ownership statement
5. Closing

Avoid paraphrasing. Make STRUCTURAL changes.
"""

        refined_text = self.refine_response(
            original_response=original_text,
            feedback=feedback_text,
            planner_output=context.planner_output
        )

        rewritten = DraftedResponse(
            email_id=context.email.email_id,
            response_body=refined_text,
            tone=context.drafted_response.tone,
            includes_apology=context.drafted_response.includes_apology,
            includes_action_items=context.drafted_response.includes_action_items,
            action_items=context.drafted_response.action_items,
            confidence_score=min(
                1.0,
                context.drafted_response.confidence_score + 0.05
            ),
            has_opening_empathy=True,  # Will be verified by reviewer
            has_issue_acknowledgement=True,
            has_action_steps=True,
            has_ownership_statement=True,
            has_proper_closing=True
        )

        context.drafted_response = rewritten
        context.draft_iteration += 1
        context.add_to_history(
            f"{self.name}: Rewrite iteration {context.draft_iteration}"
        )

        return rewritten
