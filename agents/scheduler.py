"""
Scheduler Agent: Prioritizes and schedules email responses.
"""
from models.schemas import (
    ScheduledEmail, AgentContext, UrgencyLevel
)
from datetime import datetime, timedelta
from typing import List


class SchedulerAgent:
    """
    Agent responsible for scheduling email responses based on priority.
    """
    
    def __init__(self):
        self.name = "SchedulerAgent"
    
    def schedule(self, context: AgentContext) -> ScheduledEmail:
        """
        Schedule an email response based on classification and review.
        
        Args:
            context: Complete agent context
            
        Returns:
            ScheduledEmail with scheduling information
        """
        if not all([context.classification, context.drafted_response, context.review_result]):
            raise ValueError("Email must be fully processed before scheduling")
        
        # Determine scheduled time based on urgency and approval
        scheduled_time = self._calculate_scheduled_time(
            urgency=context.classification.urgency,
            priority_score=context.classification.priority_score,
            approved=context.review_result.approved
        )
        
        # Determine initial status
        status = self._determine_status(
            approved=context.review_result.approved,
            requires_human_review=context.classification.requires_human_review
        )
        
        scheduled = ScheduledEmail(
            email_id=context.email.email_id,
            original_email=context.email,
            classification=context.classification,
            drafted_response=context.drafted_response,
            review_result=context.review_result,
            scheduled_time=scheduled_time,
            status=status,
            planner_output=context.planner_output
        )
        
        context.add_to_history(
            f"{self.name}: Scheduled for {scheduled_time.strftime('%Y-%m-%d %H:%M')} - Status: {status}"
        )
        
        return scheduled
    
    def _calculate_scheduled_time(
        self,
        urgency: UrgencyLevel,
        priority_score: float,
        approved: bool
    ) -> datetime:
        """
        Calculate when to send the response based on urgency.
        
        Returns:
            Scheduled datetime
        """
        now = datetime.now()
        
        # If not approved, schedule for manual review (far future)
        if not approved:
            return now + timedelta(days=365)  # Placeholder for manual review
        
        # Calculate delay based on urgency
        if urgency == UrgencyLevel.CRITICAL:
            # Send immediately (within 5 minutes)
            delay = timedelta(minutes=5)
        elif urgency == UrgencyLevel.HIGH:
            # Send within 1 hour
            delay = timedelta(hours=1)
        elif urgency == UrgencyLevel.MEDIUM:
            # Send within 4 hours
            delay = timedelta(hours=4)
        else:  # LOW
            # Send within 24 hours
            delay = timedelta(hours=24)
        
        # Adjust based on priority score
        if priority_score >= 8.0:
            delay = delay * 0.5  # Send sooner
        elif priority_score <= 3.0:
            delay = delay * 1.5  # Can wait longer
        
        return now + delay
    
    def _determine_status(
        self,
        approved: bool,
        requires_human_review: bool
    ) -> str:
        """Determine the initial status of the scheduled email."""
        
        if not approved:
            return "rejected"
        elif requires_human_review:
            return "pending"  # Needs human approval before sending
        else:
            return "approved"  # Can be sent automatically
    
    def prioritize_batch(
        self,
        scheduled_emails: List[ScheduledEmail]
    ) -> List[ScheduledEmail]:
        """
        Sort a batch of scheduled emails by priority.
        Now considers combined priority score from planner.
        
        Args:
            scheduled_emails: List of scheduled emails
            
        Returns:
            Sorted list (highest priority first)
        """
        def get_priority(email: ScheduledEmail) -> float:
            # Use combined priority if available from planner
            if email.planner_output:
                return email.planner_output.recommended_priority
            elif email.classification.combined_priority_score > 0:
                return email.classification.combined_priority_score
            else:
                return email.classification.priority_score
        
        return sorted(
            scheduled_emails,
            key=lambda x: (
                -get_priority(x),  # Higher priority first
                x.scheduled_time  # Earlier time first
            )
        )
    
    def get_send_queue(
        self,
        scheduled_emails: List[ScheduledEmail],
        current_time: datetime = None
    ) -> List[ScheduledEmail]:
        """
        Get emails that should be sent now.
        
        Args:
            scheduled_emails: All scheduled emails
            current_time: Current time (default: now)
            
        Returns:
            Emails ready to send
        """
        if current_time is None:
            current_time = datetime.now()
        
        return [
            email for email in scheduled_emails
            if email.status == "approved" and email.scheduled_time <= current_time
        ]
