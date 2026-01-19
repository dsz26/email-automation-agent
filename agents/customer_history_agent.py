"""
Customer History Summarizer Agent: Manages and summarizes customer conversation history.
Generates actionable CustomerInsights for use by Planner and Drafter.
"""
from models.schemas import (
    IncomingEmail, CustomerConversationHistory, ConversationEntry,
    SentimentType, EmailCategory, ResolutionStatus, DraftedResponse,
    EmailClassification, CustomerInsights, RelationshipHealth, CustomerProfile
)
from models.knowledge_base import KnowledgeBaseManager
from models.llm_interface import LLMInterface
from typing import Optional, List
from datetime import datetime, timedelta
import logging
import json

logger = logging.getLogger(__name__)


class CustomerHistoryAgent:
    """
    Agent responsible for:
    1. Looking up customer conversation history
    2. Adding new interactions to history
    3. Generating and updating conversation summaries
    4. Tracking sentiment trends and resolution status
    5. NEW: Generating actionable CustomerInsights for Planner/Drafter
    """
    
    def __init__(self, llm: LLMInterface, kb_manager: KnowledgeBaseManager):
        self.name = "CustomerHistoryAgent"
        self.llm = llm
        self.kb_manager = kb_manager
    
    def get_customer_history(self, customer_email: str) -> Optional[CustomerConversationHistory]:
        """
        Retrieve customer conversation history.
        
        Args:
            customer_email: Customer's email address
            
        Returns:
            CustomerConversationHistory or None if first contact
        """
        history = self.kb_manager.get_customer_history(customer_email)
        
        if history:
            logger.info(
                f"[HISTORY] Found {history.total_interactions} previous interactions "
                f"for {customer_email}. Sentiment trend: {history.satisfaction_trend}"
            )
        else:
            logger.info(f"[HISTORY] First contact with customer {customer_email}")
        
        return history
    
    def get_history_context_for_planner(self, history: Optional[CustomerConversationHistory]) -> str:
        """
        Generate a context summary for the Planner agent.
        
        Args:
            history: Customer conversation history (or None)
            
        Returns:
            Formatted context string for planner
        """
        if history is None or history.total_interactions == 0:
            return "First contact with customer. No previous interaction history."
        
        # Build context summary
        context_parts = [
            f"CUSTOMER HISTORY SUMMARY:",
            f"- Total previous interactions: {history.total_interactions}",
            f"- First contact: {history.first_contact.strftime('%Y-%m-%d')}",
            f"- Last contact: {history.last_contact.strftime('%Y-%m-%d')}",
            f"- Overall sentiment: {history.average_sentiment}",
            f"- Satisfaction trend: {history.satisfaction_trend}",
        ]
        
        if history.open_issues:
            context_parts.append(f"- Open issues: {', '.join(history.open_issues[:3])}")
        
        if history.resolved_issues:
            context_parts.append(f"- Previously resolved: {', '.join(history.resolved_issues[:3])}")
        
        if history.escalation_history > 0:
            context_parts.append(f"- Previous escalations: {history.escalation_history}")
        
        # Add recent conversation summaries (last 3)
        if history.conversations:
            context_parts.append("\nRECENT INTERACTIONS:")
            for conv in history.conversations[-3:]:
                context_parts.append(
                    f"  [{conv.timestamp.strftime('%Y-%m-%d')}] {conv.direction.upper()}: "
                    f"{conv.summary[:100]}..."
                )
        
        context_parts.append(f"\nOVERALL SUMMARY: {history.overall_summary}")
        
        return "\n".join(context_parts)
    
    def record_inbound_email(
        self,
        email: IncomingEmail,
        classification: EmailClassification
    ) -> CustomerConversationHistory:
        """
        Record an inbound customer email in history.
        
        Args:
            email: The incoming email
            classification: Email classification result
            
        Returns:
            Updated CustomerConversationHistory
        """
        # Create conversation entry
        entry = ConversationEntry(
            timestamp=email.received_at,
            email_id=email.email_id,
            direction="inbound",
            subject=email.subject,
            summary=self._generate_email_summary(email.body, "inbound"),
            sentiment=classification.sentiment,
            category=classification.category,
            resolution_status=ResolutionStatus.OPEN,
            key_issues=classification.key_issues[:5],
            action_taken=""
        )
        
        # Add to history
        history = self.kb_manager.add_conversation_to_history(
            customer_email=email.sender,
            customer_name=email.sender_name,
            entry=entry
        )
        
        logger.info(
            f"[HISTORY] Recorded inbound email {email.email_id} for {email.sender}. "
            f"Total interactions: {history.total_interactions}"
        )
        
        return history
    
    def record_outbound_response(
        self,
        email: IncomingEmail,
        response: DraftedResponse,
        classification: EmailClassification,
        was_escalated: bool = False,
        resolution_status: ResolutionStatus = ResolutionStatus.IN_PROGRESS
    ) -> CustomerConversationHistory:
        """
        Record an outbound response in history.
        
        Args:
            email: The original incoming email
            response: The drafted response
            classification: Email classification
            was_escalated: Whether the issue was escalated
            resolution_status: Current resolution status
            
        Returns:
            Updated CustomerConversationHistory
        """
        # Determine action taken
        if was_escalated:
            action_taken = "Escalated to appropriate team"
        elif response.action_items:
            action_taken = "; ".join(response.action_items[:3])
        else:
            action_taken = "Information provided"
        
        # Create conversation entry
        entry = ConversationEntry(
            timestamp=datetime.now(),
            email_id=f"{email.email_id}_response",
            direction="outbound",
            subject=f"RE: {email.subject}",
            summary=self._generate_email_summary(response.response_body, "outbound"),
            sentiment=None,
            category=classification.category,
            resolution_status=resolution_status,
            key_issues=classification.key_issues[:5],
            action_taken=action_taken
        )
        
        # Add to history
        history = self.kb_manager.add_conversation_to_history(
            customer_email=email.sender,
            customer_name=email.sender_name,
            entry=entry
        )
        
        # Update overall summary if we have enough interactions
        if history.total_interactions >= 2:
            history = self._update_overall_summary(history)
        
        logger.info(
            f"[HISTORY] Recorded outbound response for {email.sender}. "
            f"Resolution: {resolution_status.value}"
        )
        
        return history
    
    def _generate_email_summary(self, content: str, direction: str) -> str:
        """
        Generate a brief summary of email content.
        Uses LLM for intelligent summarization.
        """
        try:
            system_prompt = """You are a concise email summarizer. 
Summarize the email in ONE sentence (max 100 characters).
Focus on: main issue/request, any specific product mentioned, urgency level.
Do not include greetings or signatures in summary."""
            
            user_prompt = f"""Summarize this {direction} email in one brief sentence:

{content[:500]}"""
            
            summary = self.llm.generate_completion(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.3,
                max_tokens=50
            )
            
            return summary.strip()[:150]
            
        except Exception as e:
            logger.warning(f"Failed to generate summary: {e}")
            # Fallback to simple truncation
            return content[:100].replace('\n', ' ').strip() + "..."
    
    def _update_overall_summary(self, history: CustomerConversationHistory) -> CustomerConversationHistory:
        """
        Update the overall customer summary using LLM.
        """
        try:
            # Build conversation timeline
            timeline = []
            for conv in history.conversations[-10:]:  # Last 10 interactions
                timeline.append(
                    f"[{conv.timestamp.strftime('%Y-%m-%d')}] {conv.direction}: {conv.summary}"
                )
            
            system_prompt = """You are a customer relationship summarizer.
Create a brief overall summary (2-3 sentences) of the customer's history with us.
Include: main issues they've had, how satisfied they seem, any patterns.
Be objective and factual."""
            
            user_prompt = f"""Customer: {history.customer_email}
Total interactions: {history.total_interactions}
Sentiment trend: {history.satisfaction_trend}
Open issues: {', '.join(history.open_issues) if history.open_issues else 'None'}
Resolved issues: {', '.join(history.resolved_issues) if history.resolved_issues else 'None'}

Recent interaction timeline:
{chr(10).join(timeline)}

Provide a brief overall summary:"""
            
            summary = self.llm.generate_completion(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.3,
                max_tokens=100
            )
            
            history.overall_summary = summary.strip()
            self.kb_manager.save_customer_history(history)
            
        except Exception as e:
            logger.warning(f"Failed to update overall summary: {e}")
        
        return history
    
    def mark_issue_resolved(
        self,
        customer_email: str,
        issue: str
    ) -> Optional[CustomerConversationHistory]:
        """
        Mark a specific issue as resolved for a customer.
        """
        history = self.kb_manager.get_customer_history(customer_email)
        
        if history and issue in history.open_issues:
            history.open_issues.remove(issue)
            if issue not in history.resolved_issues:
                history.resolved_issues.append(issue)
            self.kb_manager.save_customer_history(history)
            logger.info(f"[HISTORY] Marked issue '{issue}' as resolved for {customer_email}")
        
        return history
    
    def increment_escalation_count(
        self,
        customer_email: str
    ) -> Optional[CustomerConversationHistory]:
        """
        Increment the escalation count for a customer.
        """
        history = self.kb_manager.get_customer_history(customer_email)
        
        if history:
            history.escalation_history += 1
            self.kb_manager.save_customer_history(history)
            logger.info(
                f"[HISTORY] Escalation count for {customer_email}: {history.escalation_history}"
            )
        
        return history
    
    # ==================== NEW: Customer Insights Generation ====================
    
    def generate_customer_insights(
        self,
        history: Optional[CustomerConversationHistory],
        profile: Optional[CustomerProfile] = None,
        current_email_sentiment: Optional[SentimentType] = None
    ) -> CustomerInsights:
        """
        Generate actionable CustomerInsights from history and profile.
        
        This is the KEY method that transforms raw history into guidance
        that Planner and Drafter can use to personalize responses.
        
        Args:
            history: Customer conversation history (or None for new customers)
            profile: Customer profile with tier/preferences
            current_email_sentiment: Sentiment of the current email
            
        Returns:
            CustomerInsights with relationship assessment and response guidance
        """
        customer_email = history.customer_email if history else "unknown"
        
        # Initialize with defaults for new customers
        if history is None or history.total_interactions == 0:
            return self._create_new_customer_insights(customer_email, profile)
        
        logger.info(f"[INSIGHTS] Generating insights for {customer_email}")
        
        # Calculate metrics
        metrics = self._calculate_customer_metrics(history)
        
        # Assess relationship health
        relationship_health = self._assess_relationship_health(history, metrics, current_email_sentiment)
        
        # Determine sentiment trend
        sentiment_trend = self._calculate_sentiment_trend(history)
        
        # Calculate churn risk
        churn_risk = self._calculate_churn_risk(metrics, relationship_health, current_email_sentiment)
        
        # Generate insights list
        insights = self._generate_insight_observations(history, metrics, profile)
        
        # Determine recommended approach
        recommended_approach, priority_boost = self._determine_approach(
            relationship_health, metrics, profile
        )
        
        # Generate talking points and things to avoid
        talking_points = self._generate_talking_points(history, profile, relationship_health)
        things_to_avoid = self._generate_things_to_avoid(history, metrics)
        
        # Determine tone guidance
        tone_guidance = self._determine_tone_guidance(
            relationship_health, current_email_sentiment, profile
        )
        
        # Get positive history notes
        positive_notes = self._extract_positive_history(history)
        
        insights_obj = CustomerInsights(
            customer_email=customer_email,
            relationship_health=relationship_health,
            sentiment_trend=sentiment_trend,
            churn_risk=churn_risk,
            total_interactions=history.total_interactions,
            interactions_last_30_days=metrics["interactions_last_30_days"],
            negative_interactions_ratio=metrics["negative_ratio"],
            avg_resolution_time_hours=metrics["avg_resolution_time"],
            escalation_count=history.escalation_history,
            open_issues_count=len(history.open_issues),
            insights=insights,
            recommended_approach=recommended_approach,
            priority_boost=priority_boost,
            talking_points=talking_points,
            things_to_avoid=things_to_avoid,
            tone_guidance=tone_guidance,
            last_issue_summary=history.conversations[-1].summary if history.conversations else "",
            unresolved_issues=history.open_issues[:5],
            positive_history_notes=positive_notes
        )
        
        logger.info(
            f"[INSIGHTS] Generated for {customer_email}: "
            f"Health={relationship_health.value}, Risk={churn_risk}, Approach={recommended_approach}"
        )
        
        return insights_obj
    
    def _create_new_customer_insights(
        self, 
        customer_email: str,
        profile: Optional[CustomerProfile]
    ) -> CustomerInsights:
        """Create insights for a new customer with no history."""
        talking_points = ["Welcome them warmly as a new customer"]
        
        if profile and profile.tier.value in ['enterprise', 'vip', 'professional']:
            talking_points.append(f"Acknowledge their {profile.tier.value} status")
        
        return CustomerInsights(
            customer_email=customer_email,
            relationship_health=RelationshipHealth.NEUTRAL,
            sentiment_trend="unknown",
            churn_risk="low",
            insights=["First contact with customer - no prior history"],
            recommended_approach="standard",
            priority_boost=0,
            talking_points=talking_points,
            things_to_avoid=["Referencing non-existent past interactions"],
            tone_guidance="warm and welcoming"
        )
    
    def _calculate_customer_metrics(self, history: CustomerConversationHistory) -> dict:
        """Calculate quantitative metrics from history."""
        now = datetime.now()
        thirty_days_ago = now - timedelta(days=30)
        
        # Count recent interactions
        recent_interactions = sum(
            1 for conv in history.conversations 
            if conv.timestamp > thirty_days_ago
        )
        
        # Calculate negative interaction ratio
        negative_sentiments = [SentimentType.NEGATIVE, SentimentType.FRUSTRATED]
        negative_count = sum(
            1 for conv in history.conversations 
            if conv.sentiment in negative_sentiments
        )
        negative_ratio = negative_count / max(history.total_interactions, 1)
        
        # Calculate average resolution time (placeholder - would need more tracking)
        avg_resolution_time = 24.0  # Default
        
        # Check for repeated issues
        all_issues = []
        for conv in history.conversations:
            all_issues.extend(conv.key_issues)
        
        issue_counts = {}
        for issue in all_issues:
            issue_lower = issue.lower()
            issue_counts[issue_lower] = issue_counts.get(issue_lower, 0) + 1
        
        repeated_issues = [issue for issue, count in issue_counts.items() if count > 1]
        
        return {
            "interactions_last_30_days": recent_interactions,
            "negative_ratio": negative_ratio,
            "negative_count": negative_count,
            "avg_resolution_time": avg_resolution_time,
            "repeated_issues": repeated_issues,
            "total_issues": len(all_issues)
        }
    
    def _assess_relationship_health(
        self,
        history: CustomerConversationHistory,
        metrics: dict,
        current_sentiment: Optional[SentimentType]
    ) -> RelationshipHealth:
        """Assess overall relationship health."""
        score = 50  # Start neutral
        
        # Adjust based on sentiment trend
        if history.satisfaction_trend == "improving":
            score += 15
        elif history.satisfaction_trend == "declining":
            score -= 20
        
        # Adjust based on negative ratio
        if metrics["negative_ratio"] > 0.5:
            score -= 25
        elif metrics["negative_ratio"] > 0.3:
            score -= 15
        elif metrics["negative_ratio"] < 0.1:
            score += 10
        
        # Adjust based on escalations
        if history.escalation_history >= 3:
            score -= 20
        elif history.escalation_history >= 1:
            score -= 10
        
        # Adjust based on open issues
        if len(history.open_issues) >= 3:
            score -= 15
        elif len(history.open_issues) >= 1:
            score -= 5
        
        # Adjust based on repeated issues
        if len(metrics.get("repeated_issues", [])) > 2:
            score -= 15
        
        # Current email sentiment impact
        if current_sentiment == SentimentType.FRUSTRATED:
            score -= 15
        elif current_sentiment == SentimentType.NEGATIVE:
            score -= 10
        elif current_sentiment == SentimentType.POSITIVE:
            score += 10
        
        # Recent high contact frequency can indicate issues
        if metrics["interactions_last_30_days"] > 5:
            score -= 10
        
        # Map score to health level
        if score >= 70:
            return RelationshipHealth.EXCELLENT
        elif score >= 50:
            return RelationshipHealth.HEALTHY
        elif score >= 30:
            return RelationshipHealth.NEUTRAL
        elif score >= 15:
            return RelationshipHealth.AT_RISK
        else:
            return RelationshipHealth.CRITICAL
    
    def _calculate_sentiment_trend(self, history: CustomerConversationHistory) -> str:
        """Calculate sentiment trend from recent interactions."""
        if len(history.sentiment_history) < 2:
            return "unknown"
        
        # Look at last 5 sentiments
        recent = history.sentiment_history[-5:]
        
        # Score sentiments
        scores = []
        for sentiment in recent:
            if sentiment == SentimentType.POSITIVE:
                scores.append(2)
            elif sentiment == SentimentType.NEUTRAL:
                scores.append(0)
            elif sentiment == SentimentType.NEGATIVE:
                scores.append(-1)
            elif sentiment == SentimentType.FRUSTRATED:
                scores.append(-2)
        
        if len(scores) < 2:
            return "stable"
        
        # Compare first half to second half
        mid = len(scores) // 2
        first_half_avg = sum(scores[:mid]) / max(mid, 1)
        second_half_avg = sum(scores[mid:]) / max(len(scores) - mid, 1)
        
        diff = second_half_avg - first_half_avg
        
        if diff > 0.5:
            return "improving"
        elif diff < -0.5:
            return "declining"
        else:
            return "stable"
    
    def _calculate_churn_risk(
        self,
        metrics: dict,
        health: RelationshipHealth,
        current_sentiment: Optional[SentimentType]
    ) -> str:
        """Calculate churn risk level."""
        if health == RelationshipHealth.CRITICAL:
            return "high"
        elif health == RelationshipHealth.AT_RISK:
            if current_sentiment in [SentimentType.FRUSTRATED, SentimentType.NEGATIVE]:
                return "high"
            return "medium"
        elif health == RelationshipHealth.NEUTRAL:
            if metrics["negative_ratio"] > 0.4:
                return "medium"
            return "low"
        else:
            return "low"
    
    def _generate_insight_observations(
        self,
        history: CustomerConversationHistory,
        metrics: dict,
        profile: Optional[CustomerProfile]
    ) -> List[str]:
        """Generate list of insight observations."""
        insights = []
        
        # Interaction frequency
        if metrics["interactions_last_30_days"] > 5:
            insights.append(
                f"High contact frequency: {metrics['interactions_last_30_days']} interactions in last 30 days"
            )
        
        # Negative ratio
        if metrics["negative_ratio"] > 0.5:
            insights.append(
                f"Majority of interactions ({metrics['negative_ratio']:.0%}) have been negative"
            )
        elif metrics["negative_ratio"] > 0.3:
            insights.append(
                f"Notable negative sentiment in {metrics['negative_ratio']:.0%} of interactions"
            )
        
        # Escalations
        if history.escalation_history > 0:
            insights.append(
                f"Customer has required {history.escalation_history} escalation(s) in the past"
            )
        
        # Open issues
        if history.open_issues:
            insights.append(
                f"Customer has {len(history.open_issues)} unresolved issue(s): {', '.join(history.open_issues[:2])}"
            )
        
        # Repeated issues
        if metrics.get("repeated_issues"):
            insights.append(
                f"Recurring issues detected: {', '.join(metrics['repeated_issues'][:2])}"
            )
        
        # Customer tenure
        tenure_days = (datetime.now() - history.first_contact).days
        if tenure_days > 365:
            insights.append(f"Long-term customer ({tenure_days // 365} year(s))")
        
        # VIP status
        if profile and profile.tier.value in ['enterprise', 'vip']:
            insights.append(f"High-value {profile.tier.value} customer (${profile.account_value:,.0f}/year)")
        
        # Satisfaction trend
        if history.satisfaction_trend == "declining":
            insights.append("Customer satisfaction has been declining over recent interactions")
        elif history.satisfaction_trend == "improving":
            insights.append("Customer satisfaction has been improving recently")
        
        return insights[:6]  # Limit to top 6 insights
    
    def _determine_approach(
        self,
        health: RelationshipHealth,
        metrics: dict,
        profile: Optional[CustomerProfile]
    ) -> tuple:
        """Determine recommended approach and priority boost."""
        # Default
        approach = "standard"
        priority_boost = 0
        
        # Critical relationship
        if health == RelationshipHealth.CRITICAL:
            approach = "executive_escalation"
            priority_boost = 5
        elif health == RelationshipHealth.AT_RISK:
            approach = "high_touch"
            priority_boost = 3
        
        # VIP/Enterprise override
        if profile and profile.tier.value in ['enterprise', 'vip']:
            if approach == "standard":
                approach = "high_touch"
            priority_boost = max(priority_boost, 3)
        
        # Win-back for declining customers
        if metrics.get("negative_ratio", 0) > 0.6 and health != RelationshipHealth.CRITICAL:
            approach = "win_back"
            priority_boost = max(priority_boost, 2)
        
        return approach, priority_boost
    
    def _generate_talking_points(
        self,
        history: CustomerConversationHistory,
        profile: Optional[CustomerProfile],
        health: RelationshipHealth
    ) -> List[str]:
        """Generate specific talking points for the response."""
        points = []
        
        # Acknowledge tenure
        tenure_days = (datetime.now() - history.first_contact).days
        if tenure_days > 180:
            points.append(f"Thank them for being a customer for {tenure_days // 30} months")
        
        # Reference past successful resolutions
        if profile and profile.successful_resolutions:
            points.append(f"Reference past successful resolution: {profile.successful_resolutions[0]}")
        
        # Acknowledge difficulties if relationship at risk
        if health in [RelationshipHealth.AT_RISK, RelationshipHealth.CRITICAL]:
            points.append("Acknowledge we haven't met their expectations recently")
            points.append("Express commitment to doing better")
        
        # VIP acknowledgment
        if profile and profile.tier.value in ['enterprise', 'vip']:
            points.append(f"Acknowledge their {profile.tier.value} status and priority support")
        
        # Open issues
        if history.open_issues:
            points.append(f"Address or acknowledge existing open issue: {history.open_issues[0]}")
        
        # Escalation history
        if history.escalation_history > 1:
            points.append("Assure them this will be handled without further escalation needed")
        
        return points[:5]
    
    def _generate_things_to_avoid(
        self,
        history: CustomerConversationHistory,
        metrics: dict
    ) -> List[str]:
        """Generate list of things to avoid in response."""
        avoid = []
        
        # Don't ask them to repeat themselves
        if history.total_interactions > 2:
            avoid.append("Asking them to repeat information they've already provided")
        
        # Don't be dismissive with escalation history
        if history.escalation_history > 0:
            avoid.append("Dismissive language or passing the buck")
        
        # Don't use generic responses for frequent contacts
        if metrics["interactions_last_30_days"] > 3:
            avoid.append("Generic template responses - they need personalized attention")
        
        # Don't reference failed solutions
        if history.open_issues:
            avoid.append("Suggesting solutions that haven't worked before")
        
        # Don't be overly cheerful with frustrated customers
        if metrics["negative_ratio"] > 0.5:
            avoid.append("Overly cheerful or dismissive tone")
        
        # Don't make promises we can't keep
        if history.escalation_history > 1:
            avoid.append("Making promises without certainty of follow-through")
        
        return avoid[:4]
    
    def _determine_tone_guidance(
        self,
        health: RelationshipHealth,
        current_sentiment: Optional[SentimentType],
        profile: Optional[CustomerProfile]
    ) -> str:
        """Determine specific tone guidance."""
        # Base on relationship health
        if health == RelationshipHealth.CRITICAL:
            tone = "deeply apologetic, urgent, and committed to resolution"
        elif health == RelationshipHealth.AT_RISK:
            tone = "empathetic, sincere, and solution-focused"
        elif health == RelationshipHealth.EXCELLENT:
            tone = "warm, appreciative, and helpful"
        else:
            tone = "professional and helpful"
        
        # Adjust for current sentiment
        if current_sentiment == SentimentType.FRUSTRATED:
            tone = f"calm, validating, and {tone}"
        elif current_sentiment == SentimentType.POSITIVE:
            tone = f"matching their positive energy, {tone}"
        
        # Adjust for communication style preference
        if profile and profile.preferred_style:
            if profile.preferred_style.value == "formal":
                tone = f"formal and {tone}"
            elif profile.preferred_style.value == "technical":
                tone = f"precise, technical, and {tone}"
            elif profile.preferred_style.value == "concise":
                tone = f"brief, direct, and {tone}"
        
        return tone
    
    def _extract_positive_history(self, history: CustomerConversationHistory) -> List[str]:
        """Extract positive notes from history that can be referenced."""
        positive_notes = []
        
        # Resolved issues
        if history.resolved_issues:
            positive_notes.append(f"Successfully resolved {len(history.resolved_issues)} issue(s) in the past")
        
        # Positive interactions
        positive_count = sum(
            1 for conv in history.conversations 
            if conv.sentiment == SentimentType.POSITIVE
        )
        if positive_count > 0:
            positive_notes.append(f"Had {positive_count} positive interaction(s)")
        
        # Long tenure
        tenure_days = (datetime.now() - history.first_contact).days
        if tenure_days > 365:
            positive_notes.append(f"Loyal customer for {tenure_days // 365}+ year(s)")
        
        return positive_notes
