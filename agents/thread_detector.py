"""
Thread Detector: Detects email threads and provides conversation context.
"""
from models.schemas import (
    IncomingEmail, EmailThread, ResolutionStatus, AgentContext
)
from models.knowledge_base import KnowledgeBaseManager
from models.llm_interface import LLMInterface
from typing import Optional, Tuple
import re
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class ThreadDetector:
    """
    Detects if an email is part of a thread and retrieves context.
    
    Detection methods:
    1. Subject line analysis (RE:, FW:, etc.)
    2. In-Reply-To header
    3. References header
    4. Subject similarity matching
    """
    
    def __init__(self, kb_manager: KnowledgeBaseManager, llm: Optional[LLMInterface] = None):
        self.kb_manager = kb_manager
        self.llm = llm
        self.name = "ThreadDetector"
        
        # Patterns for reply detection
        self.reply_patterns = [
            r'^re:\s*',
            r'^fw:\s*',
            r'^fwd:\s*',
            r'^aw:\s*',  # German
            r'^sv:\s*',  # Swedish
            r'^antw:\s*',  # German
        ]
    
    def detect_thread(self, email: IncomingEmail) -> Tuple[bool, Optional[EmailThread]]:
        """
        Detect if email is part of a thread.
        
        Args:
            email: Incoming email to analyze
            
        Returns:
            (is_reply, thread) tuple
        """
        logger.info(f"[THREAD] Analyzing email {email.email_id} for thread detection")
        
        # Method 1: Check In-Reply-To header
        if email.in_reply_to:
            logger.info(f"[THREAD] Found In-Reply-To header: {email.in_reply_to}")
            # Try to find existing thread
            thread = self._find_thread_by_reference(email.in_reply_to, email.sender)
            if thread:
                return True, thread
        
        # Method 2: Check References header
        if email.references:
            for ref in email.references:
                thread = self._find_thread_by_reference(ref, email.sender)
                if thread:
                    logger.info(f"[THREAD] Found thread via references")
                    return True, thread
        
        # Method 3: Check subject line
        is_reply_subject = self._is_reply_subject(email.subject)
        if is_reply_subject:
            # Find or create thread
            thread = self.kb_manager.find_thread_by_subject(email.subject, email.sender)
            if thread:
                logger.info(f"[THREAD] Found existing thread: {thread.thread_id}")
                return True, thread
            else:
                # Create new thread (this is first email with RE: subject we've seen)
                thread = self._create_thread_from_email(email, is_reply=True)
                logger.info(f"[THREAD] Created new thread from reply: {thread.thread_id}")
                return True, thread
        
        # Method 4: Check subject similarity with recent threads
        similar_thread = self._find_similar_thread(email)
        if similar_thread:
            logger.info(f"[THREAD] Found similar thread: {similar_thread.thread_id}")
            return True, similar_thread
        
        # No thread found - this is a new conversation
        logger.info(f"[THREAD] No thread found - new conversation")
        return False, None
    
    def _is_reply_subject(self, subject: str) -> bool:
        """Check if subject indicates a reply."""
        subject_lower = subject.lower().strip()
        for pattern in self.reply_patterns:
            if re.match(pattern, subject_lower, re.IGNORECASE):
                return True
        return False
    
    def _find_thread_by_reference(self, reference: str, customer_email: str) -> Optional[EmailThread]:
        """Find thread by message reference."""
        # The reference might be an email_id in our system
        # Try to find a thread containing this email
        try:
            # Search threads for this customer
            normalized_ref = reference.strip('<>')
            thread = self.kb_manager.get_thread(f"{customer_email}:{normalized_ref}")
            return thread
        except Exception:
            return None
    
    def _find_similar_thread(self, email: IncomingEmail) -> Optional[EmailThread]:
        """Find thread with similar subject from same customer."""
        # Only check recent threads (within last 7 days typically)
        normalized_subject = self.kb_manager._normalize_subject(email.subject)
        
        # Look for thread with same normalized subject
        thread_id = f"{email.sender}:{normalized_subject}"
        thread = self.kb_manager.get_thread(thread_id)
        
        if thread and thread.status != ResolutionStatus.RESOLVED:
            return thread
        
        return None
    
    def _create_thread_from_email(self, email: IncomingEmail, is_reply: bool = False) -> EmailThread:
        """Create new thread from email."""
        normalized_subject = self.kb_manager._normalize_subject(email.subject)
        thread_id = f"{email.sender}:{normalized_subject}"
        
        thread = EmailThread(
            thread_id=thread_id,
            subject_root=normalized_subject,
            customer_email=email.sender,
            email_ids=[email.email_id],
            started_at=email.received_at,
            last_activity=email.received_at,
            status=ResolutionStatus.OPEN,
            original_issue="",
            current_state="New inquiry" if not is_reply else "Continuation of previous conversation",
            pending_actions=[],
            summary=""
        )
        
        self.kb_manager.save_thread(thread)
        return thread
    
    def add_email_to_thread(
        self,
        email: IncomingEmail,
        thread: EmailThread,
        direction: str = "inbound"
    ) -> EmailThread:
        """Add email to existing thread."""
        if email.email_id not in thread.email_ids:
            thread.email_ids.append(email.email_id)
        
        thread.last_activity = datetime.now()
        
        self.kb_manager.save_thread(thread)
        return thread
    
    def update_thread_state(
        self,
        thread: EmailThread,
        current_state: str,
        pending_actions: Optional[list] = None,
        status: Optional[ResolutionStatus] = None
    ) -> EmailThread:
        """Update thread state after processing."""
        thread.current_state = current_state
        
        if pending_actions is not None:
            thread.pending_actions = pending_actions
        
        if status is not None:
            thread.status = status
        
        thread.last_activity = datetime.now()
        
        self.kb_manager.save_thread(thread)
        return thread
    
    def generate_thread_summary(self, thread: EmailThread, context: AgentContext) -> str:
        """Generate summary of thread for context."""
        if not self.llm:
            return self._simple_thread_summary(thread)
        
        try:
            system_prompt = """Summarize this email thread in 2-3 sentences.
Focus on: what the customer wants, what has been done, what is pending."""

            # Build conversation history
            history_parts = []
            if context.customer_conversation_history:
                for conv in context.customer_conversation_history.conversations[-5:]:
                    history_parts.append(f"[{conv.direction}] {conv.summary}")
            
            user_prompt = f"""Thread subject: {thread.subject_root}
Status: {thread.status.value}
Emails in thread: {len(thread.email_ids)}
Current state: {thread.current_state}

Recent conversation:
{chr(10).join(history_parts) if history_parts else 'No history available'}

Summarize this thread:"""

            summary = self.llm.generate_completion(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.3,
                max_tokens=100
            )
            
            thread.summary = summary.strip()
            self.kb_manager.save_thread(thread)
            
            return thread.summary
            
        except Exception as e:
            logger.warning(f"Failed to generate thread summary: {e}")
            return self._simple_thread_summary(thread)
    
    def _simple_thread_summary(self, thread: EmailThread) -> str:
        """Generate simple thread summary without LLM."""
        parts = [f"Thread about: {thread.subject_root}"]
        parts.append(f"Status: {thread.status.value}")
        parts.append(f"Messages: {len(thread.email_ids)}")
        
        if thread.current_state:
            parts.append(f"Current state: {thread.current_state}")
        
        if thread.pending_actions:
            parts.append(f"Pending: {', '.join(thread.pending_actions[:2])}")
        
        return " | ".join(parts)
    
    def get_thread_context_for_response(self, thread: EmailThread, context: AgentContext) -> str:
        """Get formatted thread context for response generation."""
        context_parts = [
            "=== THREAD CONTEXT ===",
            f"This is a CONTINUATION of an existing conversation.",
            f"Thread: {thread.subject_root}",
            f"Total messages: {len(thread.email_ids)}",
            f"Status: {thread.status.value}",
        ]
        
        if thread.current_state:
            context_parts.append(f"Current state: {thread.current_state}")
        
        if thread.pending_actions:
            context_parts.append(f"Pending actions: {', '.join(thread.pending_actions)}")
        
        if thread.original_issue:
            context_parts.append(f"Original issue: {thread.original_issue}")
        
        # Add conversation history if available
        if context.customer_conversation_history:
            history = context.customer_conversation_history
            context_parts.append("\nRecent conversation history:")
            for conv in history.conversations[-3:]:
                context_parts.append(
                    f"  [{conv.direction.upper()}] {conv.summary[:100]}"
                )
        
        context_parts.append("=" * 25)
        context_parts.append(
            "IMPORTANT: Reference previous conversation and maintain continuity."
        )
        
        return "\n".join(context_parts)
