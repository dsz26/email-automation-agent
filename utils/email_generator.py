"""
Utilities for generating mock customer emails and parsing .eml/.txt files.
Supports both .eml (RFC 822) and .txt formats as required by assignment.
"""
from models.schemas import IncomingEmail, CustomerHistory
from datetime import datetime, timedelta
from email import policy
from email.parser import BytesParser
import random
from typing import List, Optional
import os


def generate_customer_history(
    email_template: dict,
    include_history: bool = True
) -> Optional[CustomerHistory]:
    """
    Generate mock customer history for testing.
    """
    if not include_history:
        return None
    
    subject = email_template.get("subject", "").lower()
    body = email_template.get("body", "").lower()
    
    history = CustomerHistory(
        customer_id=f"cust_{random.randint(10000, 99999)}",
        previous_complaints=0,
        open_tickets=0,
        sla_breaches=0,
        is_vip=False,
        account_tenure_months=random.randint(1, 48),
        total_spend=random.uniform(100, 5000)
    )
    
    if any(word in subject + body for word in ["unacceptable", "terrible", "worst", "again", "still"]):
        history.previous_complaints = random.randint(1, 3)
        history.open_tickets = random.randint(0, 2)
    
    if any(word in email_template.get("sender", "") for word in ["enterprise", "bigco", "techcorp"]):
        history.is_vip = True
        history.total_spend = random.uniform(5000, 50000)
        history.account_tenure_months = random.randint(12, 60)
    
    if "charged twice" in body or "billing" in subject.lower():
        history.sla_breaches = random.randint(0, 1)
    
    return history


def generate_mock_emails(count: int = 10, include_history: bool = True) -> List[IncomingEmail]:
    """
    Generate realistic mock customer emails for testing.
    """
    templates = [
        {
            "sender": "john.doe@example.com",
            "sender_name": "John Doe",
            "subject": "URGENT: Cannot access my account - losing money!",
            "body": """Hi,

I've been trying to log into my account for the past 2 hours and keep getting an error message. This is costing me money as I can't access my trading platform. I have a critical trade that needs to be executed by end of day.

Error message: "Authentication failed - please try again"

This is completely unacceptable. I need this fixed IMMEDIATELY or I want a full refund.

John"""
        },
        {
            "sender": "sarah.miller@techcorp.com",
            "sender_name": "Sarah Miller",
            "subject": "Billing issue - charged twice this month",
            "body": """Hello,

I just noticed I was charged twice for my subscription this month - once on the 1st and again on the 15th. My credit card statement shows two charges of $29.00 each.

I only have one subscription and this should not have happened. Please refund the duplicate charge immediately and ensure this doesn't happen again.

I've been a customer for 2 years and never had this issue before.

Sarah Miller
Account ID: SM-78945"""
        },
        {
            "sender": "mike.johnson@gmail.com",
            "sender_name": "Mike Johnson",
            "subject": "How do I export my data?",
            "body": """Hi there,

I'm trying to export all my data from the platform but can't find the export option. I've looked in Settings and Account but don't see it anywhere.

Could you please let me know how to do this? I need to back up my data before the end of the month.

Thanks,
Mike"""
        },
        {
            "sender": "emma.davis@startup.io",
            "sender_name": "Emma Davis",
            "subject": "Love the new features!",
            "body": """Hey team,

Just wanted to say the new dashboard update is fantastic! The analytics are so much clearer now and I love the new filtering options.

One suggestion - it would be great if we could export custom reports directly from the dashboard.

Keep up the great work!

Emma"""
        },
        {
            "sender": "robert.brown@enterprise.com",
            "sender_name": "Robert Brown",
            "subject": "Disappointed with recent service quality",
            "body": """To whom it may concern,

I've been experiencing frequent outages over the past week. The platform has been down at least 3 times, each lasting 30-45 minutes.

This is impacting my team's productivity and is unacceptable for a paid service. What is being done to prevent these issues?

I expect better reliability from a professional service.

Robert Brown
Enterprise Account"""
        },
        {
            "sender": "lisa.anderson@bigco.com",
            "sender_name": "Lisa Anderson",
            "subject": "Enterprise plan pricing for 50 users",
            "body": """Hello,

We're evaluating your platform for our company and are interested in the Enterprise plan for approximately 50 users.

Could you please provide:
1. Pricing for 50 user licenses
2. Available features in Enterprise vs Professional
3. Implementation timeline
4. Any available discounts for annual payment

We're hoping to make a decision by the end of this week.

Best regards,
Lisa Anderson
Director of Operations, BigCo Inc."""
        },
        {
            "sender": "david.wilson@email.com",
            "sender_name": "David Wilson",
            "subject": "Question about mobile app",
            "body": """Hi,

Do you have a mobile app available? I'd love to be able to access the platform from my phone.

If not, are there plans to release one?

Thanks!
David"""
        },
        {
            "sender": "jennifer.lee@creative.com",
            "sender_name": "Jennifer Lee",
            "subject": "Feature request: Dark mode",
            "body": """Hello,

I spend a lot of time using your platform and would really appreciate a dark mode option. It would be much easier on the eyes, especially during evening work sessions.

Is this something you're considering adding? I know many other users would appreciate it too.

Thanks for considering this!

Jennifer"""
        },
        {
            "sender": "thomas.moore@developer.io",
            "sender_name": "Thomas Moore",
            "subject": "API integration broken after update",
            "body": """Hi Support Team,

Our API integration stopped working this morning after what appears to be an update on your end. We're getting 401 errors on all requests, even though our API keys haven't changed.

This is breaking our production application. Can you please investigate urgently?

Error details:
- Endpoint: /api/v2/data
- Status: 401 Unauthorized
- Time: Started at 9:00 AM EST

Thomas Moore
Senior Developer"""
        },
        {
            "sender": "amanda.garcia@security.com",
            "sender_name": "Amanda Garcia",
            "subject": "URGENT: Suspicious activity on my account",
            "body": """URGENT,

I just received a notification about a login from an IP address in a different country. I did NOT authorize this login.

I've changed my password immediately but I'm very concerned about the security of my account and data.

Please investigate this immediately and let me know:
1. What data was accessed
2. What security measures you're taking
3. If there are any other suspicious activities

This is extremely serious.

Amanda Garcia"""
        },
    ]
    
    emails = []
    base_time = datetime.now() - timedelta(hours=24)
    
    for i in range(count):
        template = templates[i % len(templates)]
        customer_history = generate_customer_history(template, include_history)
        
        email = IncomingEmail(
            email_id=f"email_{i+1:04d}",
            sender=template["sender"],
            sender_name=template["sender_name"],
            subject=template["subject"],
            body=template["body"],
            received_at=base_time + timedelta(minutes=random.randint(0, 1440)),
            customer_history=customer_history
        )
        
        emails.append(email)
    
    emails.sort(key=lambda x: x.received_at, reverse=True)
    return emails


def parse_eml_file(filepath: str) -> Optional[IncomingEmail]:
    """
    Parse an .eml file (RFC 822 format) into an IncomingEmail object.
    """
    try:
        with open(filepath, 'rb') as f:
            msg = BytesParser(policy=policy.default).parse(f)
        
        from_header = msg.get('From', '')
        sender_name = None
        sender_email = from_header
        
        if '<' in from_header and '>' in from_header:
            parts = from_header.split('<')
            sender_name = parts[0].strip().strip('"')
            sender_email = parts[1].split('>')[0].strip()
        
        subject = msg.get('Subject', 'No Subject')
        
        date_header = msg.get('Date', '')
        try:
            from email.utils import parsedate_to_datetime
            received_at = parsedate_to_datetime(date_header)
        except:
            received_at = datetime.now()
        
        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                if content_type == 'text/plain':
                    body = part.get_content()
                    break
                elif content_type == 'text/html' and not body:
                    body = part.get_content()
        else:
            body = msg.get_content()
        
        if isinstance(body, bytes):
            body = body.decode('utf-8', errors='ignore')
        body = body.strip()
        
        email_id = os.path.splitext(os.path.basename(filepath))[0]
        
        return IncomingEmail(
            email_id=email_id,
            sender=sender_email,
            sender_name=sender_name if sender_name else None,
            subject=subject,
            body=body,
            received_at=received_at
        )
        
    except Exception as e:
        print(f"Error parsing .eml file {filepath}: {e}")
        return None


def parse_txt_file(filepath: str) -> Optional[IncomingEmail]:
    """
    Parse a .txt file into an IncomingEmail object.
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        lines = content.split('\n')
        
        email_id = lines[0].replace('Email ID:', '').strip() if lines[0].startswith('Email ID:') else os.path.splitext(os.path.basename(filepath))[0]
        
        from_line = ""
        subject = ""
        received_at = datetime.now()
        
        for line in lines[:10]:
            if line.startswith('From:'):
                from_line = line.replace('From:', '').strip()
            elif line.startswith('Subject:'):
                subject = line.replace('Subject:', '').strip()
            elif line.startswith('Received:'):
                try:
                    date_str = line.replace('Received:', '').strip()
                    received_at = datetime.strptime(date_str, '%Y-%m-%d %H:%M:%S')
                except:
                    pass
        
        sender_name = None
        sender_email = from_line
        
        if '<' in from_line and '>' in from_line:
            sender_name = from_line.split('<')[0].strip()
            sender_email = from_line.split('<')[1].split('>')[0].strip()
        
        body = ""
        for i, line in enumerate(lines):
            if '=' * 10 in line:
                body = '\n'.join(lines[i+1:]).strip()
                break
        
        if not body:
            body = '\n'.join(lines[5:]).strip()
        
        customer_history = None
        if "--- Customer History ---" in content:
            try:
                history_section = content.split("--- Customer History ---")[1].split("="*10)[0]
                history_lines = history_section.strip().split('\n')
                history_data = {}
                for line in history_lines:
                    if ':' in line:
                        key, value = line.split(':', 1)
                        history_data[key.strip()] = value.strip()
                
                customer_history = CustomerHistory(
                    customer_id=history_data.get('Customer ID', f"cust_{random.randint(10000, 99999)}"),
                    previous_complaints=int(history_data.get('Previous Complaints', 0)),
                    open_tickets=int(history_data.get('Open Tickets', 0)),
                    sla_breaches=int(history_data.get('SLA Breaches', 0)),
                    is_vip=history_data.get('VIP', 'False') == 'True',
                    account_tenure_months=int(history_data.get('Account Tenure', '0').replace(' months', '')),
                    total_spend=float(history_data.get('Total Spend', '$0').replace('$', ''))
                )
            except:
                pass
        
        if not body:
            return None
        
        return IncomingEmail(
            email_id=email_id,
            sender=sender_email,
            sender_name=sender_name,
            subject=subject,
            body=body,
            received_at=received_at,
            customer_history=customer_history
        )
        
    except Exception as e:
        print(f"Error parsing .txt file {filepath}: {e}")
        return None


def save_emails_to_txt(emails: List[IncomingEmail], directory: str = "./data/incoming_emails"):
    """Save emails to text files."""
    os.makedirs(directory, exist_ok=True)
    
    for email in emails:
        filename = f"{directory}/{email.email_id}.txt"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(f"Email ID: {email.email_id}\n")
            f.write(f"From: {email.sender_name} <{email.sender}>\n")
            f.write(f"Received: {email.received_at.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Subject: {email.subject}\n")
            
            if email.customer_history:
                f.write(f"\n--- Customer History ---\n")
                f.write(f"Customer ID: {email.customer_history.customer_id}\n")
                f.write(f"Previous Complaints: {email.customer_history.previous_complaints}\n")
                f.write(f"Open Tickets: {email.customer_history.open_tickets}\n")
                f.write(f"SLA Breaches: {email.customer_history.sla_breaches}\n")
                f.write(f"VIP: {email.customer_history.is_vip}\n")
                f.write(f"Account Tenure: {email.customer_history.account_tenure_months} months\n")
                f.write(f"Total Spend: ${email.customer_history.total_spend:.2f}\n")
            
            f.write("\n" + "="*70 + "\n\n")
            f.write(email.body)
            f.write("\n")


def save_emails_to_eml(emails: List[IncomingEmail], directory: str = "./data/incoming_emails"):
    """Save emails to .eml format (RFC 822)."""
    from email.mime.text import MIMEText
    from email.utils import formatdate
    
    os.makedirs(directory, exist_ok=True)
    
    for email in emails:
        msg = MIMEText(email.body)
        msg['Subject'] = email.subject
        msg['From'] = f"{email.sender_name} <{email.sender}>" if email.sender_name else email.sender
        msg['To'] = "support@company.com"
        msg['Date'] = formatdate(localtime=True)
        msg['Message-ID'] = f"<{email.email_id}@example.com>"
        
        filename = f"{directory}/{email.email_id}.eml"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(msg.as_string())


def load_emails_from_directory(directory: str = "./data/incoming_emails") -> List[IncomingEmail]:
    """Load emails from a directory containing .txt and/or .eml files."""
    if not os.path.exists(directory):
        return []
    
    emails = []
    
    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)
        
        if filename.endswith('.eml'):
            email = parse_eml_file(filepath)
            if email:
                emails.append(email)
        elif filename.endswith('.txt'):
            email = parse_txt_file(filepath)
            if email:
                emails.append(email)
    
    emails.sort(key=lambda x: x.received_at, reverse=True)
    return emails


def load_emails_from_txt(directory: str = "./data/incoming_emails") -> List[IncomingEmail]:
    """Backward-compatible function that now loads both .txt and .eml files."""
    return load_emails_from_directory(directory)
