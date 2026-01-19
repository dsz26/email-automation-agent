"""
Demo scenarios for showcasing the Email Automation Agent capabilities.
Pre-loaded scenarios demonstrating different email types and system responses.
"""
from models.schemas import IncomingEmail, CustomerHistory
from datetime import datetime, timedelta
from typing import List, Dict, Any


# Demo scenario definitions
DEMO_SCENARIOS = {
    "angry_customer": {
        "name": "😡 Angry Customer → Apology + Escalation",
        "description": "Frustrated customer with billing issue, high urgency, requires empathy and escalation",
        "expected": ["Apology", "Empathy", "Escalation to Billing Team", "Ownership statement"],
        "email": IncomingEmail(
            email_id="demo_angry_001",
            sender="frustrated.customer@example.com",
            sender_name="Michael Thompson",
            subject="THIS IS UNACCEPTABLE - CHARGED $500 FOR NOTHING!!!",
            body="""I am FURIOUS right now.

I just checked my credit card statement and you charged me $500 for a service I CANCELLED two months ago! This is the THIRD time I've had billing issues with your company.

I've already spent 4 hours on hold with your support team last month for a different issue, and now THIS?! 

I want:
1. An IMMEDIATE refund of the $500
2. Compensation for my wasted time
3. An explanation of how this keeps happening

If this isn't resolved TODAY, I'm filing a complaint with the BBB and disputing all charges with my bank.

I've been a customer for 3 years and this is how you treat loyal customers?!

Extremely disappointed,
Michael Thompson
Account #: MT-789456""",
            received_at=datetime.now() - timedelta(hours=1),
            customer_history=CustomerHistory(
                customer_id="cust_mt789",
                previous_complaints=3,
                open_tickets=1,
                sla_breaches=2,
                is_vip=False,
                account_tenure_months=36,
                total_spend=2400.00
            )
        )
    },
    
    "simple_question": {
        "name": "❓ Simple Question → Quick Answer",
        "description": "Easy how-to question, low urgency, straightforward response",
        "expected": ["Direct answer", "Step-by-step instructions", "Helpful tone"],
        "email": IncomingEmail(
            email_id="demo_question_001",
            sender="newuser@gmail.com",
            sender_name="Emily Chen",
            subject="How do I change my password?",
            body="""Hi there,

I just signed up for an account and I'd like to change my password to something I can remember better.

Where do I find this option? I looked in Settings but couldn't find it.

Thanks!
Emily""",
            received_at=datetime.now() - timedelta(hours=3),
            customer_history=CustomerHistory(
                customer_id="cust_ec001",
                previous_complaints=0,
                open_tickets=0,
                sla_breaches=0,
                is_vip=False,
                account_tenure_months=1,
                total_spend=29.00
            )
        )
    },
    
    "vip_enterprise": {
        "name": "👑 VIP Enterprise → Priority Handling",
        "description": "Enterprise customer with technical issue, requires priority treatment and dedicated support",
        "expected": ["Priority acknowledgment", "Dedicated support mention", "Faster SLA", "Technical escalation"],
        "email": IncomingEmail(
            email_id="demo_vip_001",
            sender="cto@bigcorp.com",
            sender_name="David Anderson",
            subject="Production API outage affecting 10,000 users",
            body="""URGENT - Production Issue

Our integration with your API has been returning 503 errors for the past 30 minutes. This is affecting approximately 10,000 of our end users.

Details:
- Endpoint: /api/v2/transactions
- Error: 503 Service Unavailable
- Started: 2:30 PM EST
- Impact: Complete service disruption

We are an Enterprise customer paying $50,000/year and expect immediate attention to this matter. Our SLA guarantees 99.99% uptime and 15-minute response time for critical issues.

Please escalate immediately to your engineering team and provide:
1. Status update within 15 minutes
2. Root cause analysis
3. ETA for resolution

David Anderson
CTO, BigCorp Inc.
Enterprise Account #: ENT-50001""",
            received_at=datetime.now() - timedelta(minutes=15),
            customer_history=CustomerHistory(
                customer_id="cust_bigcorp",
                previous_complaints=1,
                open_tickets=0,
                sla_breaches=0,
                is_vip=True,
                account_tenure_months=48,
                total_spend=200000.00
            )
        )
    },
    
    "positive_feedback": {
        "name": "😊 Positive Feedback → Appreciation + Upsell",
        "description": "Happy customer with feature suggestion, opportunity for engagement",
        "expected": ["Thank you", "Acknowledge feedback", "Feature consideration", "Subtle upsell opportunity"],
        "email": IncomingEmail(
            email_id="demo_positive_001",
            sender="happy.user@startup.io",
            sender_name="Jessica Williams",
            subject="Love your product! Quick suggestion",
            body="""Hey team!

Just wanted to reach out and say how much I LOVE your platform. I've been using it for 6 months now and it's completely transformed how our team collaborates.

The new dashboard update last week was fantastic - exactly what we needed!

One small suggestion: it would be amazing if we could set up automated weekly reports. Right now I manually export data every Monday which takes about 30 minutes.

Is this something you're considering? I'd happily pay extra for this feature!

Thanks for building such a great product.

Best,
Jessica Williams
Marketing Manager, StartupIO""",
            received_at=datetime.now() - timedelta(hours=5),
            customer_history=CustomerHistory(
                customer_id="cust_jw456",
                previous_complaints=0,
                open_tickets=0,
                sla_breaches=0,
                is_vip=False,
                account_tenure_months=6,
                total_spend=174.00
            )
        )
    },
    
    "security_incident": {
        "name": "🔒 Security Concern → Urgent Investigation",
        "description": "Account security issue requiring immediate attention and security team escalation",
        "expected": ["Immediate acknowledgment", "Security team escalation", "Account protection steps", "Investigation promise"],
        "email": IncomingEmail(
            email_id="demo_security_001",
            sender="concerned.user@company.com",
            sender_name="Robert Martinez",
            subject="URGENT: Unauthorized access to my account",
            body="""SECURITY ALERT

I just received an email notification about a login from Russia at 3:47 AM. I live in California and was asleep at that time.

I've already:
- Changed my password
- Enabled 2FA

But I'm extremely worried about:
1. What data might have been accessed?
2. Were any changes made to my account?
3. How did they get my password?
4. Is my payment information safe?

I have sensitive business documents stored in my account. This is a serious security breach and I need immediate answers.

Please investigate urgently and provide a full security audit of my account.

Robert Martinez
Account: rm-secure-789""",
            received_at=datetime.now() - timedelta(minutes=30),
            customer_history=CustomerHistory(
                customer_id="cust_rm789",
                previous_complaints=0,
                open_tickets=0,
                sla_breaches=0,
                is_vip=False,
                account_tenure_months=18,
                total_spend=540.00
            )
        )
    },
    
    "cancellation_request": {
        "name": "👋 Cancellation → Retention Attempt",
        "description": "Customer wanting to cancel, opportunity for retention",
        "expected": ["Acknowledge request", "Ask for feedback", "Offer alternatives", "Respect decision"],
        "email": IncomingEmail(
            email_id="demo_cancel_001",
            sender="leaving@email.com",
            sender_name="Amanda Foster",
            subject="Please cancel my subscription",
            body="""Hi,

I'd like to cancel my subscription effective immediately.

The main reasons:
- I'm not using the product as much as I thought I would
- The price increased last month without much notice
- Some features I need are only in the more expensive plan

Please confirm cancellation and let me know if there's anything I need to do.

Thanks,
Amanda""",
            received_at=datetime.now() - timedelta(hours=2),
            customer_history=CustomerHistory(
                customer_id="cust_af234",
                previous_complaints=1,
                open_tickets=0,
                sla_breaches=0,
                is_vip=False,
                account_tenure_months=8,
                total_spend=232.00
            )
        )
    }
}


def get_demo_scenarios() -> Dict[str, Dict[str, Any]]:
    """Get all available demo scenarios."""
    return DEMO_SCENARIOS


def get_demo_scenario(scenario_id: str) -> Dict[str, Any]:
    """Get a specific demo scenario by ID."""
    return DEMO_SCENARIOS.get(scenario_id)


def get_demo_email(scenario_id: str) -> IncomingEmail:
    """Get the email object for a specific demo scenario."""
    scenario = DEMO_SCENARIOS.get(scenario_id)
    if scenario:
        return scenario["email"]
    return None


def get_all_demo_emails() -> List[IncomingEmail]:
    """Get all demo emails for batch processing."""
    return [scenario["email"] for scenario in DEMO_SCENARIOS.values()]


def get_scenario_names() -> Dict[str, str]:
    """Get scenario IDs mapped to their display names."""
    return {
        scenario_id: scenario["name"] 
        for scenario_id, scenario in DEMO_SCENARIOS.items()
    }
