"""
Review Agent: Quality checks, hallucination detection, and self-reflection for drafted responses.
Supports up to 3 iterations of review based on original instructions.

Self-Reflection Checks (merged):
- Policy grounding verification
- Personalization validation
- Thread context consideration
- All issues addressed
"""
from models.schemas import (
    DraftedResponse, ReviewResult, AgentContext, EmailClassification,
    SelfReflectionResult, PolicyAttribution
)
from models.llm_interface import LLMInterface
from typing import Dict, Any, List, Tuple, Optional
import logging
import re
import uuid

logger = logging.getLogger(__name__)


class ReviewAgent:
    """
    Agent responsible for reviewing drafted responses for quality,
    appropriateness, hallucinations, and self-reflection checks.
    
    Includes merged self-reflection:
    - Verifies all customer issues are addressed
    - Checks promises are grounded in policy
    - Validates personalization was applied
    - Confirms thread context was considered
    
    Supports iterative review loop (max 3 iterations) based on original instructions.
    """
    
    def __init__(self, llm: LLMInterface, max_iterations: int = 3):
        self.llm = llm
        self.name = "ReviewAgent"
        self.max_iterations = max_iterations
    
    def verify_rewrite(self, context: AgentContext) -> ReviewResult:
        """
        Verify whether the drafter applied the original rewrite_plan.
        Uses the ORIGINAL instructions stored in context, not new critiques.
        NO new suggestions allowed - only checks compliance.
        """
        # Always use the original review instructions
        original_plan = context.original_review_instructions
        rewritten = context.drafted_response.response_body
        current_iteration = context.draft_iteration

        logger.info(f"[REVIEW] Verifying rewrite - Iteration {current_iteration}/{self.max_iterations}")
        logger.info(f"[REVIEW] Checking against original instructions: {original_plan}")

        system_prompt = """You are verifying whether rewrite instructions were followed.

═══════════════════════════════════════════════════════════════════════════════
CRITICAL RULES
═══════════════════════════════════════════════════════════════════════════════
- Do NOT introduce new issues
- Do NOT suggest improvements
- ONLY check compliance with the provided rewrite_plan
- Answer strictly YES or NO per instruction
- Check for the MANDATORY 5-SECTION STRUCTURE:
  1. Opening empathy
  2. Issue acknowledgement
  3. Action/next steps
  4. Ownership statement
  5. Closing
═══════════════════════════════════════════════════════════════════════════════
"""

        user_prompt = f"""
═══════════════════════════════════════════════════════════════════════════════
ORIGINAL REWRITE PLAN (from first review)
═══════════════════════════════════════════════════════════════════════════════
{chr(10).join(f"• {step}" for step in original_plan)}

═══════════════════════════════════════════════════════════════════════════════
REWRITTEN RESPONSE
═══════════════════════════════════════════════════════════════════════════════
{rewritten}

═══════════════════════════════════════════════════════════════════════════════
VERIFICATION TASK
═══════════════════════════════════════════════════════════════════════════════
Check if the rewritten response correctly applied ALL rewrite steps.
Also verify the 5-section structure is present.

Respond ONLY in valid JSON:
- rewrite_applied: boolean (true if ALL instructions were followed)
- missing_steps: list of specific instructions that were NOT followed (empty if none)
- structure_complete: boolean (true if all 5 sections are present)
- missing_sections: list of missing sections (empty if none)
"""

        result = self.llm.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            expected_fields=["rewrite_applied", "missing_steps", "structure_complete", "missing_sections"],
            temperature=0.0
        )

        # Determine approval
        instructions_followed = result["rewrite_applied"]
        structure_complete = result.get("structure_complete", True)
        approved = instructions_followed and structure_complete

        # Combine missing items for issues_found
        issues = []
        if result["missing_steps"]:
            issues.extend([f"Missing instruction: {step}" for step in result["missing_steps"]])
        if result.get("missing_sections"):
            issues.extend([f"Missing section: {section}" for section in result["missing_sections"]])

        review = ReviewResult(
            email_id=context.email.email_id,
            approved=approved,
            quality_score=context.review_result.quality_score,  # Keep original score
            issues_found=issues,
            suggestions=[],  # No new suggestions in verification
            rewrite_plan=original_plan,  # Keep original plan
            rewrite_applied=approved,
            hallucination_check=True,
            tone_appropriate=True,
            reasoning=(
                f"Iteration {current_iteration}: Rewrite verified successfully"
                if approved
                else f"Iteration {current_iteration}: Missing items - {issues}"
            ),
            iteration=current_iteration,
            original_review_instructions=original_plan
        )

        context.review_result = review
        context.add_to_history(
            f"{self.name}: Verification iteration {current_iteration} - "
            f"{'APPROVED' if approved else 'NEEDS MORE WORK'}"
        )

        return review

    def review(self, context: AgentContext) -> ReviewResult:
        """
        Review a drafted response for quality and accuracy.
        
        Args:
            context: Agent context with email, classification, and drafted response
            
        Returns:
            ReviewResult with approval decision and feedback
        """
        email = context.email
        classification = context.classification
        drafted = context.drafted_response
        
        if not drafted or not classification:
            raise ValueError("Email must be classified and drafted before review")
        
        # Check for hallucinations
        hallucination_check = self.llm.check_for_hallucinations(
            original_context=f"Subject: {email.subject}\n\n{email.body}\n\nKnowledge Base: {context.knowledge_base_context}",
            generated_response=drafted.response_body
        )
        
        # Check tone appropriateness
        tone_check = self.llm.validate_tone(
            email_sentiment=classification.sentiment.value,
            response=drafted.response_body
        )
        
        # Comprehensive quality review
        quality_check = self._perform_quality_review(
            email=email,
            classification=classification,
            drafted=drafted,
            context=context
        )
        
        # Compile all checks into final review
        approved, issues, suggestions, quality_score = self._compile_review_results(
            hallucination_check=hallucination_check,
            tone_check=tone_check,
            quality_check=quality_check,
            drafted=drafted
        )
        
        rewrite_plan = quality_check.get("rewrite_plan", [])

        review = ReviewResult(
            email_id=email.email_id,
            approved=approved,
            quality_score=quality_score,
            issues_found=issues,
            suggestions=suggestions,
            rewrite_plan=rewrite_plan,
            hallucination_check=not hallucination_check["has_hallucination"],
            tone_appropriate=tone_check["is_appropriate"],
            reasoning=self._build_reasoning(
                hallucination_check,
                tone_check,
                quality_check
            ),
            iteration=0,
            original_review_instructions=rewrite_plan  # Store for future iterations
        )

        logger.info(
            f"[REVIEW DEBUG] Rewrite plan for {email.email_id}: "
            f"{review.rewrite_plan if review.rewrite_plan else 'EMPTY'}"
        )

        # Update context
        context.review_result = review
        status = "APPROVED" if approved else "REJECTED"
        context.add_to_history(f"{self.name}: {status} - Quality Score: {quality_score:.1f}/10")
        
        return review

    def initial_review(self, context: AgentContext) -> ReviewResult:
        """
        Perform a single, authoritative critique and generate rewrite_plan.
        This is the FIRST review - instructions generated here are used for all iterations.
        """
        email = context.email
        classification = context.classification
        drafted = context.drafted_response

        logger.info(f"[REVIEW] Initial review for email {email.email_id}")

        quality_check = self._perform_quality_review(
            email=email,
            classification=classification,
            drafted=drafted,
            context=context
        )

        rewrite_plan = quality_check.get("rewrite_plan", [])
        
        # Ensure we have actionable instructions
        if not rewrite_plan or len(rewrite_plan) < 1:
            rewrite_plan = [
                "Ensure opening empathy is specific to customer's situation",
                "Acknowledge each issue the customer raised explicitly",
                "Provide specific action steps with realistic timelines",
                "Include a clear ownership statement",
                "End with professional closing and offer for follow-up"
            ]

        review = ReviewResult(
            email_id=email.email_id,
            approved=False,  # Initial review always requires at least one pass
            quality_score=quality_check["quality_score"],
            issues_found=quality_check["specific_issues"],
            suggestions=quality_check["improvement_suggestions"],
            rewrite_plan=rewrite_plan,
            rewrite_applied=None,
            hallucination_check=True,
            tone_appropriate=True,
            reasoning="Initial review completed. Rewrite required.",
            iteration=0,
            original_review_instructions=rewrite_plan  # Store original instructions
        )

        # Store original instructions in context for all future iterations
        context.original_review_instructions = rewrite_plan
        context.review_result = review
        context.add_to_history(f"{self.name}: Initial review completed - {len(rewrite_plan)} instructions generated")

        logger.info(f"[REVIEW] Generated {len(rewrite_plan)} rewrite instructions")

        return review

    def _perform_quality_review(
        self,
        email,
        classification: EmailClassification,
        drafted: DraftedResponse,
        context: AgentContext
    ) -> Dict[str, Any]:
        """Perform comprehensive quality review using LLM."""
        
        system_prompt = """You are a quality assurance specialist reviewing customer service email responses.

═══════════════════════════════════════════════════════════════════════════════
EVALUATION CRITERIA
═══════════════════════════════════════════════════════════════════════════════
1. COMPLETENESS - Does it address ALL customer concerns?
2. ACCURACY - Is information correct based on provided context?
3. PROFESSIONALISM - Is tone appropriate for the situation?
4. CLARITY - Is the message clear and well-structured?
5. HELPFULNESS - Does it provide actionable information?
6. SAFETY - Does it avoid unauthorized promises?
7. STRUCTURE - Does it follow the 5-section format?

═══════════════════════════════════════════════════════════════════════════════
MANDATORY 5-SECTION STRUCTURE CHECK
═══════════════════════════════════════════════════════════════════════════════
Every response MUST have:
1. Opening empathy - Greeting + understanding of situation
2. Issue acknowledgement - Naming each issue raised
3. Action/next steps - Specific actions with timelines
4. Ownership statement - Taking responsibility
5. Closing - Offer for follow-up + professional sign-off

═══════════════════════════════════════════════════════════════════════════════
LANGUAGE QUALITY CHECK
═══════════════════════════════════════════════════════════════════════════════
Flag if response contains:
- Vague phrases: "soon", "shortly", "we'll see", "in due time"
- Non-committal language: "possibly", "maybe", "might"
- Generic empathy: "I understand how you feel" without specifics
- Passive voice avoiding ownership: "this will be handled"
═══════════════════════════════════════════════════════════════════════════════
"""

        kb_context_str = "\n".join(context.knowledge_base_context) if context.knowledge_base_context else "None available"
        
        # Include planner context if available
        planner_context = ""
        if context.planner_output:
            planner_context = f"""
PLANNER INTENT:
- Primary Goal: {context.planner_output.response_intent.primary_goal}
- Tone Direction: {context.planner_output.response_intent.tone_direction}
- Key Points to Address: {', '.join(context.planner_output.response_intent.key_points_to_address)}
- Business Impact: {context.planner_output.business_impact_score.total_impact_score}/10
- Customer Risk: {context.planner_output.customer_risk_score.total_risk_score}
"""
        
        user_prompt = f"""
═══════════════════════════════════════════════════════════════════════════════
QUALITY REVIEW REQUEST
═══════════════════════════════════════════════════════════════════════════════

ORIGINAL CUSTOMER EMAIL:
From: {email.sender}
Subject: {email.subject}
Body:
{email.body}

───────────────────────────────────────────────────────────────────────────────
CLASSIFICATION:
Category: {classification.category.value}
Urgency: {classification.urgency.value}
Sentiment: {classification.sentiment.value}
Key Issues: {', '.join(classification.key_issues)}
{planner_context}
───────────────────────────────────────────────────────────────────────────────
KNOWLEDGE BASE CONTEXT:
{kb_context_str}

───────────────────────────────────────────────────────────────────────────────
DRAFTED RESPONSE TO REVIEW:
{drafted.response_body}

═══════════════════════════════════════════════════════════════════════════════
REVIEW REQUIREMENTS
═══════════════════════════════════════════════════════════════════════════════
1. Check if ALL 5 mandatory sections are present
2. Identify any vague or non-committal language
3. Verify all customer issues are addressed
4. Generate SPECIFIC rewrite instructions

Respond ONLY in valid JSON with these fields:
- addresses_all_issues: boolean
- is_professional: boolean
- is_clear: boolean
- is_helpful: boolean
- avoids_unauthorized_promises: boolean
- has_all_five_sections: boolean
- missing_sections: list of missing section names
- vague_language_found: list of vague phrases found
- quality_score: float (0-10)
- strengths: list of strengths
- weaknesses: list of weaknesses
- specific_issues: list of concrete problems found
- improvement_suggestions: list of suggestions
- rewrite_plan: list of AT LEAST 3 step-by-step rewrite instructions (be SPECIFIC)
"""

        result = self.llm.generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            expected_fields=[
                "addresses_all_issues",
                "is_professional",
                "is_clear",
                "is_helpful",
                "avoids_unauthorized_promises",
                "has_all_five_sections",
                "missing_sections",
                "vague_language_found",
                "quality_score",
                "strengths",
                "weaknesses",
                "specific_issues",
                "improvement_suggestions",
                "rewrite_plan",
            ],
            temperature=0.2
        )
        
        return result
    
    def _compile_review_results(
        self,
        hallucination_check: Dict[str, Any],
        tone_check: Dict[str, Any],
        quality_check: Dict[str, Any],
        drafted: DraftedResponse
    ) -> tuple[bool, list[str], list[str], float]:
        """
        Compile all review checks into final decision.
        
        Returns:
            (approved, issues, suggestions, quality_score)
        """
        issues = []
        suggestions = []
        
        # Hallucination checks
        if hallucination_check["has_hallucination"]:
            issues.append(f"Hallucination detected: {hallucination_check['hallucination_type']}")
            issues.extend(hallucination_check["problematic_claims"])
            suggestions.append(hallucination_check["recommendation"])
        
        # Tone checks
        if not tone_check["is_appropriate"]:
            issues.append(f"Inappropriate tone: {tone_check['detected_tone']}")
            issues.extend(tone_check["issues"])
        
        # Quality checks
        if not quality_check["addresses_all_issues"]:
            issues.append("Does not address all customer issues")
        if not quality_check["is_professional"]:
            issues.append("Lacks professional tone")
        if not quality_check["is_clear"]:
            issues.append("Response is unclear or confusing")
        if not quality_check["is_helpful"]:
            issues.append("Response is not sufficiently helpful")
        if not quality_check["avoids_unauthorized_promises"]:
            issues.append("Contains unauthorized promises or commitments")
        
        # Structure checks
        if not quality_check.get("has_all_five_sections", True):
            missing = quality_check.get("missing_sections", [])
            issues.append(f"Missing mandatory sections: {', '.join(missing)}")
        
        # Vague language checks
        vague = quality_check.get("vague_language_found", [])
        if vague:
            issues.append(f"Vague language found: {', '.join(vague[:3])}")
        
        issues.extend(quality_check["specific_issues"])
        suggestions.extend(quality_check["improvement_suggestions"])
        
        # Calculate final quality score
        quality_score = quality_check["quality_score"]
        
        # Penalize for hallucinations
        if hallucination_check["has_hallucination"]:
            quality_score *= 0.5
        
        # Penalize for tone issues
        if not tone_check["is_appropriate"]:
            quality_score *= 0.8
        
        # Penalize for low confidence
        if drafted.confidence_score < 0.6:
            quality_score *= 0.9
        
        # Penalize for missing structure
        if not quality_check.get("has_all_five_sections", True):
            quality_score *= 0.85
        
        # Approval decision
        approved = (
            quality_score >= 6.5 and
            not hallucination_check["has_hallucination"] and
            tone_check["is_appropriate"] and
            quality_check.get("has_all_five_sections", True)
        )
        
        return approved, issues, suggestions, quality_score
    
    def _build_reasoning(
        self,
        hallucination_check: Dict[str, Any],
        tone_check: Dict[str, Any],
        quality_check: Dict[str, Any]
    ) -> str:
        """Build comprehensive reasoning for the review decision."""
        
        reasoning_parts = []
        
        # Hallucination summary
        if hallucination_check["has_hallucination"]:
            reasoning_parts.append(
                f"⚠️ HALLUCINATION: {hallucination_check['hallucination_type']} "
                f"(Confidence: {hallucination_check['confidence']:.2f})"
            )
        else:
            reasoning_parts.append("✓ No hallucinations detected")
        
        # Tone summary
        if tone_check["is_appropriate"]:
            reasoning_parts.append(f"✓ Appropriate tone: {tone_check['detected_tone']}")
        else:
            reasoning_parts.append(f"✗ Tone issue: {tone_check['detected_tone']}")
        
        # Structure summary
        if quality_check.get("has_all_five_sections", True):
            reasoning_parts.append("✓ All 5 sections present")
        else:
            missing = quality_check.get("missing_sections", [])
            reasoning_parts.append(f"✗ Missing sections: {', '.join(missing)}")
        
        # Quality summary
        reasoning_parts.append(f"Quality Score: {quality_check['quality_score']:.1f}/10")
        
        if quality_check["strengths"]:
            reasoning_parts.append(f"Strengths: {', '.join(quality_check['strengths'][:3])}")
        
        if quality_check["weaknesses"]:
            reasoning_parts.append(f"Weaknesses: {', '.join(quality_check['weaknesses'][:3])}")
        
        return " | ".join(reasoning_parts)
    
    # ==================== SELF-REFLECTION METHODS (Merged) ====================
    
    def perform_self_reflection(self, context: AgentContext) -> SelfReflectionResult:
        """
        Perform self-reflection checks on the drafted response.
        This is called as part of the review process.
        
        Checks:
        1. All customer issues addressed
        2. Tone matches situation
        3. Promises are grounded in policy
        4. No hallucinations (quick check)
        5. Personalization applied
        6. Thread context used (if applicable)
        
        Returns:
            SelfReflectionResult with findings
        """
        email = context.email
        drafted = context.drafted_response
        
        if not drafted:
            raise ValueError("No drafted response to reflect on")
        
        logger.info(f"[SELF-REFLECTION] Performing reflection for email {email.email_id}")
        
        reflection_id = f"reflection_{uuid.uuid4().hex[:8]}"
        confidence_before = drafted.confidence_score
        
        # Run all reflection checks
        checks = self._run_reflection_checks(context)
        
        # Collect issues and suggestions
        issues_found = []
        suggestions = []
        
        for check_name, passed, issue, suggestion in checks:
            if not passed:
                issues_found.append(f"{check_name}: {issue}")
                if suggestion:
                    suggestions.append(suggestion)
        
        # Calculate confidence after reflection
        passed_count = sum(1 for _, passed, _, _ in checks if passed)
        total_checks = len(checks)
        confidence_after = (passed_count / total_checks) * confidence_before if total_checks > 0 else confidence_before
        
        # Determine if response needs modification
        response_modified = len(issues_found) > 2
        modification_summary = ""
        if issues_found:
            modification_summary = f"Found {len(issues_found)} issue(s): {'; '.join(issues_found[:2])}"
        
        result = SelfReflectionResult(
            reflection_id=reflection_id,
            email_id=email.email_id,
            addresses_all_issues=checks[0][1] if len(checks) > 0 else True,
            tone_matches_situation=checks[1][1] if len(checks) > 1 else True,
            promises_are_grounded=checks[2][1] if len(checks) > 2 else True,
            no_hallucinations=checks[3][1] if len(checks) > 3 else True,
            personalization_applied=checks[4][1] if len(checks) > 4 else True,
            thread_context_used=checks[5][1] if len(checks) > 5 else True,
            issues_found=issues_found,
            suggested_improvements=suggestions,
            confidence_before=confidence_before,
            confidence_after=confidence_after,
            response_modified=response_modified,
            modification_summary=modification_summary
        )
        
        # Store in context
        context.self_reflection = result
        
        # Also update drafted response with reflection
        if drafted:
            drafted.self_reflection = result
        
        logger.info(
            f"[SELF-REFLECTION] Complete. Passed: {passed_count}/{total_checks}, "
            f"Confidence: {confidence_before:.2f} -> {confidence_after:.2f}"
        )
        
        return result
    
    def _run_reflection_checks(self, context: AgentContext) -> List[Tuple[str, bool, str, str]]:
        """
        Run all self-reflection checks.
        
        Returns:
            List of (check_name, passed, issue_description, suggestion)
        """
        checks = []
        
        # Check 1: Addresses all issues
        check1 = self._check_addresses_all_issues(context)
        checks.append(("Addresses all issues", *check1))
        
        # Check 2: Tone matches situation
        check2 = self._check_tone_appropriate(context)
        checks.append(("Tone appropriate", *check2))
        
        # Check 3: Promises grounded in policy
        check3 = self._check_promises_grounded(context)
        checks.append(("Promises grounded", *check3))
        
        # Check 4: No hallucinations (quick rule-based check)
        check4 = self._check_no_hallucinations_quick(context)
        checks.append(("No hallucinations", *check4))
        
        # Check 5: Personalization applied
        check5 = self._check_personalization(context)
        checks.append(("Personalization", *check5))
        
        # Check 6: Thread context used
        check6 = self._check_thread_context(context)
        checks.append(("Thread context", *check6))
        
        return checks
    
    def _check_addresses_all_issues(self, context: AgentContext) -> Tuple[bool, str, str]:
        """Check if response addresses all customer issues."""
        if not context.classification:
            return True, "", ""
        
        key_issues = context.classification.key_issues
        if not key_issues:
            return True, "", ""
        
        response = context.drafted_response.response_body.lower()
        
        missing_issues = []
        for issue in key_issues:
            # Check if issue keywords appear in response
            issue_words = [w for w in issue.lower().split() if len(w) > 3]
            if issue_words and not any(word in response for word in issue_words):
                missing_issues.append(issue)
        
        if missing_issues:
            return (
                False,
                f"Missing coverage of: {', '.join(missing_issues[:2])}",
                f"Add acknowledgment of: {missing_issues[0]}"
            )
        
        return True, "", ""
    
    def _check_tone_appropriate(self, context: AgentContext) -> Tuple[bool, str, str]:
        """Check if tone matches customer sentiment."""
        if not context.classification:
            return True, "", ""
        
        sentiment = context.classification.sentiment.value
        response = context.drafted_response.response_body.lower()
        
        # Check for apology if customer is frustrated/negative
        if sentiment in ['frustrated', 'negative']:
            apology_words = ['sorry', 'apologize', 'apologies', 'regret', 'understand your frustration']
            has_apology = any(word in response for word in apology_words)
            
            if not has_apology:
                return (
                    False,
                    "No apology for frustrated customer",
                    "Add sincere apology at the beginning"
                )
        
        # Check for empathy markers
        empathy_words = ['understand', 'appreciate', 'thank you', 'hear you']
        has_empathy = any(word in response for word in empathy_words)
        
        if not has_empathy:
            return (
                False,
                "Response lacks empathy markers",
                "Add empathetic acknowledgment"
            )
        
        return True, "", ""
    
    def _check_promises_grounded(self, context: AgentContext) -> Tuple[bool, str, str]:
        """Check if promises are grounded in policy."""
        if not context.planner_output:
            return True, "", ""
        
        response = context.drafted_response.response_body.lower()
        cannot_promise = context.planner_output.response_intent.cannot_promise or []
        
        # Check for forbidden promises
        promise_indicators = ['will', 'guarantee', 'promise', 'definitely', 'certainly', 'assured']
        
        for forbidden in cannot_promise:
            forbidden_lower = forbidden.lower()
            if forbidden_lower in response:
                # Check if it's in a promise context
                for indicator in promise_indicators:
                    if indicator in response:
                        return (
                            False,
                            f"May promise forbidden item: {forbidden}",
                            f"Remove or qualify statement about: {forbidden}"
                        )
        
        return True, "", ""
    
    def _check_no_hallucinations_quick(self, context: AgentContext) -> Tuple[bool, str, str]:
        """Quick rule-based hallucination and placeholder check."""
        response = context.drafted_response.response_body
        response_lower = response.lower()
        
        # Check for PLACEHOLDER patterns (CRITICAL)
        placeholder_patterns = [
            (r'\[insert\s+[^\]]+\]', "Placeholder [insert ...]"),
            (r'\[link\]', "Placeholder [link]"),
            (r'\[url\]', "Placeholder [url]"),
            (r'\[date\]', "Placeholder [date]"),
            (r'\[year\]', "Placeholder [year]"),
            (r'\[name\]', "Placeholder [name]"),
            (r'\[email\]', "Placeholder [email]"),
            (r'\[phone\]', "Placeholder [phone]"),
            (r'\[number\]', "Placeholder [number]"),
            (r'\[time\]', "Placeholder [time]"),
            (r'\[amount\]', "Placeholder [amount]"),
            (r'\[your\s+[^\]]+\]', "Placeholder [your ...]"),
            (r'\[our\s+[^\]]+\]', "Placeholder [our ...]"),
            (r'\[specific\s+[^\]]+\]', "Placeholder [specific ...]"),
            (r'\[\w+\s+here\]', "Placeholder [... here]"),
            (r'<insert\s+[^>]+>', "Placeholder <insert ...>"),
            (r'XXX+', "Placeholder XXX"),
            (r'TBD', "Placeholder TBD"),
            (r'\[TBA\]', "Placeholder TBA"),
        ]
        
        for pattern, description in placeholder_patterns:
            if re.search(pattern, response, re.IGNORECASE):
                return (
                    False,
                    f"Contains placeholder text: {description}",
                    "Remove placeholder and either provide real info or omit entirely"
                )
        
        # Check for specific patterns that might indicate hallucination
        suspicious_patterns = [
            (r'\$\d{3,}', "Large dollar amount"),
            (r'\d+%\s*(off|discount)', "Discount percentage"),
            (r'within\s+\d+\s+(minutes?|hours?)\s+(you\s+)?will\s+receive', "Specific delivery promise"),
            (r'i\s+can\s+confirm\s+that\s+your', "Unverified confirmation"),
        ]
        
        for pattern, description in suspicious_patterns:
            if re.search(pattern, response_lower):
                # Check if this is backed by knowledge base
                kb_context = " ".join(context.knowledge_base_context) if context.knowledge_base_context else ""
                if not re.search(pattern, kb_context.lower()):
                    return (
                        False,
                        f"Potential hallucination: {description}",
                        f"Verify {description} is from policy or remove"
                    )
        
        return True, "", ""
    
    def _check_personalization(self, context: AgentContext) -> Tuple[bool, str, str]:
        """Check if response is personalized."""
        response = context.drafted_response.response_body
        email = context.email
        
        # Check for name usage
        if email.sender_name:
            name_parts = email.sender_name.split()
            name_used = any(part in response for part in name_parts if len(part) > 2)
            
            if not name_used:
                return (
                    False,
                    "Customer name not used",
                    f"Address customer by name: {email.sender_name}"
                )
        
        # Check for tier acknowledgment if VIP/Enterprise
        if context.customer_profile:
            tier = context.customer_profile.tier.value
            if tier in ['enterprise', 'vip', 'professional']:
                priority_words = ['priority', 'valued', 'important', 'dedicated', 'premium']
                if not any(word in response.lower() for word in priority_words):
                    return (
                        False,
                        f"{tier.upper()} customer not given priority acknowledgment",
                        "Acknowledge customer's tier/importance"
                    )
        
        return True, "", ""
    
    def _check_thread_context(self, context: AgentContext) -> Tuple[bool, str, str]:
        """Check if thread context was considered for replies."""
        # If not a reply, this check passes
        if not context.email.is_reply and not context.email_thread:
            return True, "", ""
        
        response = context.drafted_response.response_body.lower()
        
        # Check for conversation continuation markers
        continuation_words = [
            'following up', 'as discussed', 'regarding your previous',
            'continuing', 'as mentioned', 'in our last', 'previously',
            'as we discussed', 'further to', 'in response to your'
        ]
        
        if not any(phrase in response for phrase in continuation_words):
            return (
                False,
                "Reply doesn't acknowledge previous conversation",
                "Add reference to previous discussion"
            )
        
        return True, "", ""
    
    def get_self_reflection_summary(self, result: SelfReflectionResult) -> str:
        """Get a formatted summary of self-reflection results."""
        lines = [
            "=== SELF-REFLECTION SUMMARY ===",
            f"Issues Addressed: {'✓' if result.addresses_all_issues else '✗'}",
            f"Tone Appropriate: {'✓' if result.tone_matches_situation else '✗'}",
            f"Promises Grounded: {'✓' if result.promises_are_grounded else '✗'}",
            f"No Hallucinations: {'✓' if result.no_hallucinations else '✗'}",
            f"Personalization: {'✓' if result.personalization_applied else '✗'}",
            f"Thread Context: {'✓' if result.thread_context_used else '✗'}",
            f"Confidence: {result.confidence_before:.2f} → {result.confidence_after:.2f}",
        ]
        
        if result.issues_found:
            lines.append(f"Issues: {', '.join(result.issues_found[:3])}")
        
        return "\n".join(lines)
