"""
Coordinator Agent: Orchestrates the entire email processing workflow.
Features: Thread Detection, Customer Personalization, Harmful Content Check,
Policy-Grounded Planner with Hybrid Search, Self-Reflection (in Reviewer), and Feedback Loop.
Supports: Async batch processing for improved performance.
"""
from models.schemas import (
    IncomingEmail, ScheduledEmail, AgentContext, SystemConfig,
    ConversationEntry, ResolutionStatus, HarmfulContentCheckResult,
    EmailClassification, DraftedResponse, ReviewResult,
    UrgencyLevel, SentimentType, EmailCategory,
    CustomerProfile, PolicyAttribution, HumanFeedback
)
from models.llm_interface import LLMInterface
from models.knowledge_base import KnowledgeBaseManager
from agents.classifier import ClassifierAgent
from agents.planner import PlannerAgent
from agents.drafter import DraftingAgent, EMAIL_SIGNATURE
from agents.reviewer import ReviewAgent
from agents.scheduler import SchedulerAgent
from agents.harmful_content_checker import HarmfulContentChecker
from agents.customer_history_agent import CustomerHistoryAgent
from agents.thread_detector import ThreadDetector
from typing import List, Optional, Callable
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import asyncio
import logging
import uuid

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CoordinatorAgent:
    """
    Master agent that coordinates the email processing pipeline.
    
    Enhanced Pipeline:
    1. Thread Detection (multi-turn handling)
    2. Customer Profile Lookup (personalization)
    3. Harmful Content Check
    4. Customer History Lookup
    5. Classify email
    6. Plan response (hybrid search, source attribution)
    7. Draft response (with personalization)
    8. Self-Reflection (integrated in reviewer)
    9. Review (up to 3 iterations)
    10. Schedule
    11. Update Customer History
    12. (Optional) Process Human Feedback
    """
    
    def __init__(
        self,
        config: SystemConfig,
        kb_manager: Optional[KnowledgeBaseManager] = None
    ):
        self.config = config
        self.llm = LLMInterface(config)
        self.kb_manager = kb_manager
        
        self.max_review_iterations = getattr(config, 'max_review_iterations', 3)
        
        # Initialize all agents
        self.harmful_checker = HarmfulContentChecker()
        self.thread_detector = ThreadDetector(self.kb_manager, self.llm) if self.kb_manager else None
        self.history_agent = CustomerHistoryAgent(self.llm, self.kb_manager) if self.kb_manager else None
        self.classifier = ClassifierAgent(self.llm)
        self.planner = PlannerAgent(self.llm, self.kb_manager) if self.kb_manager else None
        self.drafter = DraftingAgent(self.llm, self.kb_manager)
        self.reviewer = ReviewAgent(self.llm, max_iterations=self.max_review_iterations)  # Self-reflection merged in
        self.scheduler = SchedulerAgent()
        
        self.name = "CoordinatorAgent"
        logger.info(
            f"Coordinator initialized "
            f"(thread detection, self-reflection in reviewer, personalization enabled)"
        )
    
    def process_email(self, email: IncomingEmail) -> ScheduledEmail:
        """Process a single email through the complete enhanced pipeline."""
        logger.info(f"Processing email {email.email_id} from {email.sender}")
        
        context = AgentContext(
            email=email,
            max_iterations=self.max_review_iterations
        )
        context.add_to_history(f"{self.name}: Starting enhanced pipeline")
        
        try:
            # Step 0a: Thread Detection
            self._detect_thread(email, context)
            
            # Step 0b: Customer Profile Lookup
            self._load_customer_profile(email, context)
            
            # Step 0c: Harmful Content Check
            harmful_result = self.harmful_checker.check_content(email)
            context.harmful_content_check = harmful_result
            
            if harmful_result.is_harmful:
                logger.warning(f"Harmful content detected in email {email.email_id}")
                return self._handle_harmful_content(email, harmful_result, context)
            
            # Step 1: Customer History Lookup
            history_summary = self._get_customer_history(email, context)
            
            # Step 2: Classify the email
            logger.info(f"Step 2: Classifying email {email.email_id}")
            classification = self.classifier.classify(context)
            logger.info(
                f"Classification: {classification.category.value} - "
                f"{classification.urgency.value} - {classification.sentiment.value}"
            )
            
            # Step 2b: Generate Customer Insights (NEW - uses classification sentiment)
            self._generate_customer_insights(context, classification)
            
            # Record inbound email
            if self.history_agent:
                self.history_agent.record_inbound_email(email, classification)
            
            # Step 3: Plan the response (now includes customer insights)
            logger.info(f"Step 3: Planning response (with customer insights)")
            planner_output = self._plan_response(context, history_summary)
            
            # Step 4: Draft response with personalization
            logger.info(f"Step 4: Drafting response with personalization")
            drafted = self.drafter.draft_response(context)
            self._add_personalization_notes(context)
            logger.info(f"Initial draft created ({len(drafted.response_body)} chars)")
            
            # Step 5: Self-Reflection (using reviewer's integrated method)
            logger.info(f"Step 5: Self-reflection (integrated in reviewer)")
            reflection_result = self.reviewer.perform_self_reflection(context)
            
            if reflection_result.issues_found:
                logger.info(f"Self-reflection found {len(reflection_result.issues_found)} issue(s)")
                # Issues will be addressed in the review iteration loop
            
            # Step 6: Review with iteration loop
            logger.info(f"Step 6: Review process")
            final_review = self._review_with_iterations(context)
            
            # Step 7: Schedule the response
            logger.info(f"Step 7: Scheduling email {email.email_id}")
            scheduled = self.scheduler.schedule(context)
            scheduled.planner_output = planner_output
            
            # Step 8: Update history and thread
            self._finalize_processing(email, context, planner_output, scheduled)
            
            logger.info(
                f"Completed: {scheduled.scheduled_time.strftime('%Y-%m-%d %H:%M')} - "
                f"Status: {scheduled.status}"
            )
            
            return scheduled
            
        except Exception as e:
            logger.error(f"Error processing email {email.email_id}: {str(e)}")
            context.add_to_history(f"{self.name}: Error - {str(e)}")
            raise
    
    def _detect_thread(self, email: IncomingEmail, context: AgentContext):
        """Detect if email is part of a thread."""
        logger.info(f"Step 0a: Detecting email thread")
        if self.thread_detector:
            is_reply, thread = self.thread_detector.detect_thread(email)
            if is_reply and thread:
                email.is_reply = True
                email.thread_id = thread.thread_id
                context.email_thread = thread
                self.thread_detector.add_email_to_thread(email, thread, "inbound")
                logger.info(f"Email is part of thread: {thread.thread_id} ({len(thread.email_ids)} emails)")
    
    def _load_customer_profile(self, email: IncomingEmail, context: AgentContext):
        """Load customer profile for personalization."""
        logger.info(f"Step 0b: Loading customer profile")
        if self.kb_manager:
            profile = self.kb_manager.get_customer_profile(email.sender)
            if profile:
                context.customer_profile = profile
                email.customer_profile = profile
                logger.info(
                    f"Profile: Tier={profile.tier.value}, Style={profile.preferred_style.value}, "
                    f"TZ={profile.timezone or 'unknown'}"
                )
    
    def _get_customer_history(self, email: IncomingEmail, context: AgentContext) -> str:
        """Get customer history, generate insights, and thread context."""
        logger.info(f"Step 1: Looking up customer history")
        history_summary = "First contact with customer"
        
        if self.history_agent:
            customer_history = self.history_agent.get_customer_history(email.sender)
            if customer_history:
                history_summary = self.history_agent.get_history_context_for_planner(customer_history)
                context.customer_conversation_history = customer_history
                logger.info(f"Found {customer_history.total_interactions} previous interactions")
                
                # Add past resolution success info for personalization
                if context.customer_profile and context.customer_profile.successful_resolutions:
                    history_summary += f"\n\nPAST SUCCESSFUL RESOLUTIONS: {', '.join(context.customer_profile.successful_resolutions[:3])}"
        
        # Add thread context if available
        if context.email_thread and self.thread_detector:
            thread_context = self.thread_detector.get_thread_context_for_response(
                context.email_thread, context
            )
            history_summary = f"{history_summary}\n\n{thread_context}"
        
        return history_summary
    
    def _generate_customer_insights(self, context: AgentContext, classification: Optional[EmailClassification] = None):
        """Generate actionable customer insights for Planner and Drafter."""
        logger.info(f"Step 1b: Generating customer insights")
        
        if self.history_agent:
            # Get current email sentiment if we have classification
            current_sentiment = classification.sentiment if classification else None
            
            # Generate insights from history + profile
            insights = self.history_agent.generate_customer_insights(
                history=context.customer_conversation_history,
                profile=context.customer_profile,
                current_email_sentiment=current_sentiment
            )
            
            context.customer_insights = insights
            
            logger.info(
                f"Insights: Health={insights.relationship_health.value}, "
                f"Churn Risk={insights.churn_risk}, Approach={insights.recommended_approach}, "
                f"Priority Boost=+{insights.priority_boost}"
            )
            
            return insights
        
        return None
    
    def _plan_response(self, context: AgentContext, history_summary: str):
        """Plan response with hybrid search, source attribution, and customer insights."""
        if self.planner:
            # Enhance history summary with customer insights
            enhanced_summary = history_summary
            
            if context.customer_insights:
                insights = context.customer_insights
                insights_section = f"""

═══════════════════════════════════════════════════════════════════════════════
CUSTOMER INSIGHTS (USE THIS TO GUIDE YOUR RESPONSE)
═══════════════════════════════════════════════════════════════════════════════
Relationship Health: {insights.relationship_health.value.upper()}
Sentiment Trend: {insights.sentiment_trend}
Churn Risk: {insights.churn_risk.upper()}
Recommended Approach: {insights.recommended_approach}

KEY OBSERVATIONS:
{chr(10).join(f'• {obs}' for obs in insights.insights[:5])}

TALKING POINTS (include these in response):
{chr(10).join(f'✓ {point}' for point in insights.talking_points[:4])}

THINGS TO AVOID:
{chr(10).join(f'✗ {avoid}' for avoid in insights.things_to_avoid[:4])}

TONE GUIDANCE: {insights.tone_guidance}
═══════════════════════════════════════════════════════════════════════════════
"""
                enhanced_summary = f"{history_summary}{insights_section}"
            
            planner_output = self.planner.plan(context, customer_history_summary=enhanced_summary)
            
            # Apply priority boost from insights
            if context.customer_insights and context.customer_insights.priority_boost > 0:
                boost = context.customer_insights.priority_boost
                planner_output.recommended_priority = min(10.0, planner_output.recommended_priority + boost)
                logger.info(f"Applied priority boost of +{boost} from customer insights")
            
            # Extract policy attributions for transparency
            if planner_output.relevant_policies:
                for policy_title in planner_output.relevant_policies[:3]:
                    context.policy_attributions.append(
                        PolicyAttribution(
                            policy_id=f"policy_{policy_title.lower().replace(' ', '_')}",
                            policy_title=policy_title,
                            quoted_content="",  # Would be filled by detailed extraction
                            used_for="Response grounding"
                        )
                    )
            
            logger.info(
                f"Planning complete: Intent={planner_output.response_intent.intent_type.value}, "
                f"Policies referenced={len(planner_output.relevant_policies)}"
            )
            return planner_output
        
        # Fallback
        from agents.planner import PlannerAgent
        fallback = PlannerAgent(self.llm, self.kb_manager)
        return fallback.plan(context, customer_history_summary=history_summary)
    
    def _add_personalization_notes(self, context: AgentContext):
        """Add personalization notes to drafted response."""
        notes = []
        
        if context.customer_profile:
            profile = context.customer_profile
            notes.append(f"Customer tier: {profile.tier.value}")
            notes.append(f"Communication style: {profile.preferred_style.value}")
            if profile.timezone:
                notes.append(f"Timezone considered: {profile.timezone}")
        
        if context.email_thread:
            notes.append("Thread context used - continuation of conversation")
        
        if context.customer_conversation_history:
            history = context.customer_conversation_history
            notes.append(f"Past interactions considered: {history.total_interactions}")
            if history.resolved_issues:
                notes.append(f"Previously resolved issues: {len(history.resolved_issues)}")
        
        # Check customer profile for successful resolutions
        if context.customer_profile and context.customer_profile.successful_resolutions:
            notes.append(f"Known working solutions referenced")
        
        # Add customer insights info
        if context.customer_insights:
            insights = context.customer_insights
            notes.append(f"Relationship health: {insights.relationship_health.value}")
            notes.append(f"Churn risk: {insights.churn_risk}")
            notes.append(f"Recommended approach: {insights.recommended_approach}")
            if insights.priority_boost > 0:
                notes.append(f"Priority boosted by +{insights.priority_boost}")
        
        if context.drafted_response:
            context.drafted_response.personalization_notes = notes
    
    def _review_with_iterations(self, context: AgentContext):
        """Perform review with up to max_iterations."""
        logger.info("  Initial review...")
        initial_review = self.reviewer.initial_review(context)
        
        if not initial_review.rewrite_plan or len(initial_review.rewrite_plan) == 0:
            logger.info("  No rewrite needed - approving initial draft")
            initial_review.approved = True
            context.review_result = initial_review
            return initial_review
        
        logger.info(f"  Generated {len(initial_review.rewrite_plan)} rewrite instructions")
        current_review = initial_review
        
        for iteration in range(1, self.max_review_iterations + 1):
            logger.info(f"  Iteration {iteration}/{self.max_review_iterations}")
            
            self.drafter.rewrite_with_feedback(context=context, review_feedback=current_review)
            verification_review = self.reviewer.verify_rewrite(context)
            current_review = verification_review
            
            if verification_review.approved:
                logger.info(f"  Approved after {iteration} iteration(s)")
                return verification_review
        
        if current_review.quality_score >= 6.0:
            current_review.approved = True
            logger.info("  Approved based on acceptable quality")
        
        return current_review
    
    def _finalize_processing(
        self,
        email: IncomingEmail,
        context: AgentContext,
        planner_output,
        scheduled: ScheduledEmail
    ):
        """Finalize processing - update history and thread."""
        resolution_status = ResolutionStatus.IN_PROGRESS
        if planner_output.requires_escalation:
            resolution_status = ResolutionStatus.ESCALATED
        
        # Record outbound response
        if self.history_agent:
            self.history_agent.record_outbound_response(
                email=email,
                response=context.drafted_response,
                classification=context.classification,
                was_escalated=planner_output.requires_escalation,
                resolution_status=resolution_status
            )
            
            if planner_output.requires_escalation:
                self.history_agent.increment_escalation_count(email.sender)
        
        # Update thread
        if context.email_thread and self.thread_detector:
            self.thread_detector.update_thread_state(
                thread=context.email_thread,
                current_state="Response sent" if scheduled.status == "approved" else "Pending review",
                status=resolution_status
            )
    
    def _handle_harmful_content(
        self,
        email: IncomingEmail,
        harmful_result: HarmfulContentCheckResult,
        context: AgentContext
    ) -> ScheduledEmail:
        """Handle emails flagged as harmful content."""
        rejection_response = self.harmful_checker.get_rejection_response(
            harmful_result, sender_name=email.sender_name
        )
        
        classification = EmailClassification(
            email_id=email.email_id,
            urgency=UrgencyLevel.HIGH,
            sentiment=SentimentType.NEGATIVE,
            category=EmailCategory.GENERAL,
            priority_score=10.0,
            key_issues=["Harmful content detected"],
            requires_human_review=True,
            confidence_score=1.0,
            reasoning=f"Harmful content detected: {harmful_result.rejection_reason}"
        )
        context.classification = classification
        
        draft = DraftedResponse(
            email_id=email.email_id,
            response_body=rejection_response,
            tone="professional",
            includes_apology=False,
            action_items=["Flagged for human review"],
            confidence_score=1.0
        )
        context.drafted_response = draft
        
        review = ReviewResult(
            email_id=email.email_id,
            approved=True,
            quality_score=10.0,
            issues_found=["Harmful content - standard rejection"],
            hallucination_check=True,
            tone_appropriate=True,
            reasoning="Harmful content rejection",
            iteration=0
        )
        context.review_result = review
        
        return ScheduledEmail(
            email_id=email.email_id,
            original_email=email,
            classification=classification,
            drafted_response=draft,
            review_result=review,
            scheduled_time=datetime.now() + timedelta(minutes=5),
            status="pending"
        )
    
    # ==================== Human Feedback Loop ====================
    
    def process_human_feedback(
        self,
        email_id: str,
        feedback_type: str,
        original_response: str,
        edited_response: Optional[str] = None,
        feedback_notes: str = "",
        issues: Optional[List[str]] = None,
        tone_correction: Optional[str] = None,
        policy_violation: Optional[str] = None,
        reviewer_id: Optional[str] = None
    ):
        """
        Process human feedback for learning.
        
        Args:
            email_id: Original email ID
            feedback_type: 'approved', 'edited', or 'rejected'
            original_response: The AI-generated response
            edited_response: Human-edited version (if edited)
            feedback_notes: Reviewer notes
            issues: Issues identified
            tone_correction: How tone should change
            policy_violation: Which policy was violated
            reviewer_id: Who reviewed
        """
        if not self.kb_manager:
            logger.warning("Cannot process feedback - no knowledge base")
            return
        
        feedback = HumanFeedback(
            feedback_id=f"feedback_{uuid.uuid4().hex[:8]}",
            email_id=email_id,
            response_id=f"{email_id}_response",
            feedback_type=feedback_type,
            original_response=original_response,
            edited_response=edited_response,
            feedback_notes=feedback_notes,
            issues_identified=issues or [],
            tone_correction=tone_correction,
            content_correction=edited_response if edited_response else None,
            policy_violation=policy_violation,
            reviewer_id=reviewer_id
        )
        
        self.kb_manager.save_feedback(feedback)
        logger.info(f"Feedback saved: {feedback_type} for email {email_id}")
        
        # If feedback includes a successful resolution pattern, learn it
        if feedback_type == "approved" and edited_response:
            # Extract what worked from the edit
            # This would be more sophisticated in production
            pass
    
    def get_feedback_insights(self) -> dict:
        """Get insights from feedback for improvement."""
        if not self.kb_manager:
            return {}
        
        return self.kb_manager.get_feedback_stats()
    
    # ==================== Batch Processing ====================
    
    def process_batch(
        self,
        emails: List[IncomingEmail],
        return_all: bool = True
    ) -> List[ScheduledEmail]:
        """Process multiple emails in batch."""
        logger.info(f"Processing batch of {len(emails)} emails")
        
        scheduled_emails = []
        errors = []
        
        for i, email in enumerate(emails, 1):
            logger.info(f"Processing email {i}/{len(emails)}: {email.email_id}")
            
            try:
                scheduled = self.process_email(email)
                scheduled_emails.append(scheduled)
            except Exception as e:
                logger.error(f"Failed to process email {email.email_id}: {str(e)}")
                errors.append((email.email_id, str(e)))
                
                if return_all:
                    scheduled_emails.append(self._create_failed_email(email, str(e)))
        
        logger.info(f"Batch complete: {len(scheduled_emails)} processed, {len(errors)} errors")
        
        scheduled_emails = self.scheduler.prioritize_batch(scheduled_emails)
        return scheduled_emails
    
    def _create_failed_email(self, email: IncomingEmail, error: str) -> ScheduledEmail:
        """Create a failed scheduled email."""
        return ScheduledEmail(
            email_id=email.email_id,
            original_email=email,
            classification=EmailClassification(
                email_id=email.email_id,
                urgency=UrgencyLevel.MEDIUM,
                sentiment=SentimentType.NEUTRAL,
                category=EmailCategory.GENERAL,
                priority_score=5.0,
                key_issues=["Processing failed"],
                requires_human_review=True,
                confidence_score=0.0,
                reasoning=f"Error: {error}"
            ),
            drafted_response=DraftedResponse(
                email_id=email.email_id,
                response_body="[Processing failed - requires manual handling]",
                tone="error",
                confidence_score=0.0
            ),
            review_result=ReviewResult(
                email_id=email.email_id,
                approved=False,
                quality_score=0.0,
                issues_found=[error],
                hallucination_check=False,
                tone_appropriate=False,
                reasoning="Processing failed"
            ),
            scheduled_time=datetime.now() + timedelta(days=365),
            status="rejected"
        )
    
    # ==================== Batch Processing (Parallel) ====================
    
    def process_emails_batch(
        self,
        emails: List[IncomingEmail],
        max_workers: int = 3,
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ) -> List[ScheduledEmail]:
        """
        Process multiple emails in parallel using ThreadPoolExecutor.
        
        Args:
            emails: List of emails to process
            max_workers: Maximum concurrent workers (default 3 to respect rate limits)
            progress_callback: Optional callback(current, total, status) for progress updates
            
        Returns:
            List of ScheduledEmail results
        """
        results = []
        total = len(emails)
        completed = 0
        
        logger.info(f"[BATCH] Starting parallel processing of {total} emails with {max_workers} workers")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_email = {
                executor.submit(self._process_email_safe, email): email 
                for email in emails
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_email):
                email = future_to_email[future]
                completed += 1
                
                try:
                    result = future.result()
                    results.append(result)
                    status = f"Processed: {email.subject[:30]}..."
                    logger.info(f"[BATCH] {completed}/{total} - {status}")
                except Exception as e:
                    logger.error(f"[BATCH] Failed to process {email.email_id}: {e}")
                    # Create failed result
                    results.append(self._create_failed_scheduled_email(email, str(e)))
                    status = f"Failed: {email.subject[:30]}..."
                
                if progress_callback:
                    progress_callback(completed, total, status)
        
        logger.info(f"[BATCH] Completed processing {total} emails")
        return results
    
    def _process_email_safe(self, email: IncomingEmail) -> ScheduledEmail:
        """Process email with exception handling for batch processing."""
        try:
            return self.process_email(email)
        except Exception as e:
            logger.error(f"Error processing email {email.email_id}: {e}")
            return self._create_failed_scheduled_email(email, str(e))
    
    async def process_emails_batch_async(
        self,
        emails: List[IncomingEmail],
        max_concurrent: int = 3,
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ) -> List[ScheduledEmail]:
        """
        Process multiple emails using asyncio with semaphore for rate limiting.
        
        Args:
            emails: List of emails to process
            max_concurrent: Maximum concurrent tasks
            progress_callback: Optional callback for progress updates
            
        Returns:
            List of ScheduledEmail results
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        results = []
        total = len(emails)
        completed = [0]  # Use list for mutable counter in closure
        
        logger.info(f"[ASYNC BATCH] Starting async processing of {total} emails")
        
        async def process_with_semaphore(email: IncomingEmail) -> ScheduledEmail:
            async with semaphore:
                # Run sync process_email in thread pool
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None, 
                    self._process_email_safe, 
                    email
                )
                completed[0] += 1
                
                if progress_callback:
                    status = f"Processed: {email.subject[:30]}..."
                    progress_callback(completed[0], total, status)
                
                return result
        
        # Create tasks for all emails
        tasks = [process_with_semaphore(email) for email in emails]
        
        # Wait for all to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle any exceptions
        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"[ASYNC BATCH] Task failed: {result}")
                final_results.append(self._create_failed_scheduled_email(emails[i], str(result)))
            else:
                final_results.append(result)
        
        logger.info(f"[ASYNC BATCH] Completed processing {total} emails")
        return final_results
    
    def get_processing_stats(self, scheduled_emails: List[ScheduledEmail]) -> dict:
        """Get statistics about processed emails."""
        if not scheduled_emails:
            return {
                "total": 0,
                "approved": 0,
                "rejected": 0,
                "pending": 0,
                "avg_quality_score": 0.0,
                "avg_business_impact": 0.0,
                "high_priority_count": 0,
                "escalated_count": 0,
                "with_thread": 0,
                "with_personalization": 0,
                "harmful_content_count": 0
            }
        
        high_priority = sum(
            1 for e in scheduled_emails 
            if e.classification.urgency.value in ['critical', 'high']
        )
        
        # Calculate average business impact
        business_impacts = [
            e.planner_output.business_impact_score.total_impact_score 
            for e in scheduled_emails 
            if e.planner_output and e.planner_output.business_impact_score
        ]
        avg_business_impact = sum(business_impacts) / len(business_impacts) if business_impacts else 0.0
        
        stats = {
            "total": len(scheduled_emails),
            "approved": sum(1 for e in scheduled_emails if e.status == "approved"),
            "rejected": sum(1 for e in scheduled_emails if e.status == "rejected"),
            "pending": sum(1 for e in scheduled_emails if e.status == "pending"),
            "avg_quality_score": sum(e.review_result.quality_score for e in scheduled_emails) / len(scheduled_emails),
            "avg_business_impact": avg_business_impact,
            "high_priority_count": high_priority,
            "escalated_count": 0,
            "with_thread": 0,
            "with_personalization": 0,
            "harmful_content_count": 0
        }
        
        for e in scheduled_emails:
            if e.planner_output:
                if e.planner_output.requires_escalation:
                    stats["escalated_count"] += 1
                if e.planner_output.harmful_content_detected:
                    stats["harmful_content_count"] += 1
            if hasattr(e.drafted_response, 'personalization_notes') and e.drafted_response.personalization_notes:
                stats["with_personalization"] += 1
        
        return stats
