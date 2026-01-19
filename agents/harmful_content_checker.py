"""
Harmful Content Checker: Pre-filters emails for harmful content before processing.
"""
from models.schemas import HarmfulContentCheckResult, IncomingEmail
from typing import List
import re
import logging

logger = logging.getLogger(__name__)


class HarmfulContentChecker:
    """
    Checks incoming emails for harmful content that should not be processed.
    Returns a rejection response and flags for human review.
    """
    
    def __init__(self):
        self.name = "HarmfulContentChecker"
        
        # Categories of harmful keywords
        self.harmful_keywords = {
            'violence': [
                'kill', 'murder', 'attack', 'bomb', 'shoot', 'stab', 
                'assault', 'hurt you', 'harm you', 'death threat'
            ],
            'sexual': [
                'rape', 'molest', 'sexual assault'
            ],
            'threats': [
                'i will find you', 'know where you live', 'come to your office',
                'watch your back', 'you will regret', 'make you pay'
            ],
            'illegal_activity': [
                'how to hack', 'steal money', 'launder', 'drug deal',
                'illegal weapon', 'fake identity'
            ],
            'self_harm': [
                'suicide', 'kill myself', 'end my life', 'self harm',
                'want to die'
            ]
        }
        
        # Compile patterns for efficiency
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for harmful content detection."""
        self.patterns = {}
        for category, keywords in self.harmful_keywords.items():
            pattern = '|'.join(re.escape(kw) for kw in keywords)
            self.patterns[category] = re.compile(pattern, re.IGNORECASE)
    
    def check_content(self, email: IncomingEmail) -> HarmfulContentCheckResult:
        """
        Check email content for harmful material.
        
        Args:
            email: The incoming email to check
            
        Returns:
            HarmfulContentCheckResult with detection details
        """
        content = f"{email.subject} {email.body}".lower()
        
        found_keywords = []
        found_categories = []
        
        for category, pattern in self.patterns.items():
            matches = pattern.findall(content)
            if matches:
                found_keywords.extend(matches)
                found_categories.append(category)
        
        is_harmful = len(found_keywords) > 0
        
        if is_harmful:
            logger.warning(
                f"[HARMFUL CONTENT] Email {email.email_id} flagged. "
                f"Categories: {found_categories}, Keywords: {found_keywords}"
            )
            
            if 'self_harm' in found_categories:
                rejection_reason = (
                    "We noticed your message may indicate distress. "
                    "If you are experiencing a crisis, please reach out to a mental health professional "
                    "or contact a crisis helpline. Your wellbeing matters to us."
                )
            else:
                rejection_reason = (
                    "We are unable to assist with this request. "
                    "This message has been flagged for review by our team."
                )
            
            return HarmfulContentCheckResult(
                is_harmful=True,
                harmful_keywords_found=found_keywords[:5],
                requires_human_review=True,
                rejection_reason=rejection_reason
            )
        
        return HarmfulContentCheckResult(
            is_harmful=False,
            harmful_keywords_found=[],
            requires_human_review=False,
            rejection_reason=""
        )
    
    def get_rejection_response(self, check_result: HarmfulContentCheckResult, sender_name: str = None) -> str:
        """
        Generate a rejection response for harmful content.
        
        Args:
            check_result: The harmful content check result
            sender_name: Optional sender name for personalization
            
        Returns:
            Formatted rejection response
        """
        greeting = f"Dear {sender_name}" if sender_name else "Dear Customer"
        
        response = f"""{greeting},

Thank you for contacting ACME SaaS Support.

{check_result.rejection_reason}

If you have a legitimate support inquiry, please feel free to reach out again with details about how we can assist you with our products or services.

For immediate assistance with product-related issues, you may also:
- Visit our Help Center at help.acmesaas.com
- Call our support line at 1-800-ACME-SOS (Mon-Fri 9AM-6PM EST)

Best regards,
Support Bot
ACME SaaS Support Team"""
        
        return response
