# Email Automation Agent

An AI-powered multi-agent system for automating customer email responses with intelligent prioritization, policy-grounded responses, and quality assurance.

## Table of Contents

- [Agent Orchestration Strategy](#agent-orchestration-strategy)
- [Email Prioritization and Response Generation Logic](#email-prioritization-and-response-generation-logic)
- [Quickstart](#quickstart)
- [Configuration](#configuration)

---

## Agent Orchestration Strategy

The email automation system uses a coordinator-based multi-agent architecture where a central Coordinator Agent orchestrates seven specialized sub-agents, each responsible for a specific task in the email processing pipeline. This design follows the single-responsibility principle, making the system modular and easy to maintain.

When an email arrives, the Coordinator first runs three parallel pre-processing checks: the Thread Detector identifies if the email is part of an ongoing conversation by analyzing subject lines and email headers, the Customer History Agent retrieves past interactions and generates actionable insights about the customer relationship, and the Harmful Content Checker screens for inappropriate content that should be rejected.

Once pre-processing completes, the email flows through the main pipeline sequentially. The Classifier Agent analyzes the email to determine its category (support, billing, complaint, etc.), urgency level, and customer sentiment. These classifications, combined with customer insights, feed into the Planner Agent, which uses RAG (Retrieval Augmented Generation) to search the knowledge base for relevant policies. The Planner decides the response strategy, including what can and cannot be promised based on company policy, whether escalation is needed, and which SLA timelines to cite.

The Drafter Agent then generates the actual response, grounded in the Planner's instructions and policy documents. The response length and structure adapt based on email complexity - simple questions receive short, direct answers while complaints get fuller responses with empathy and detailed action steps. The Reviewer Agent performs quality checks including self-reflection for hallucinations, placeholder text, and tone appropriateness. If issues are found, the draft goes back to the Drafter for revision, with up to three iterations allowed.

Finally, the Scheduler Agent determines when to send the response based on priority scores, with critical issues scheduled within 15 minutes and lower priority items within 24-48 hours. Throughout this process, a shared context object accumulates data from each agent, ensuring downstream agents have access to all relevant information from earlier stages.

---

## Email Prioritization and Response Generation Logic

Email prioritization uses a multi-factor scoring system that combines three key dimensions: classification-based priority, business impact, and customer risk. The classification score comes from urgency level (critical issues score 10, low priority scores 2.5) adjusted by sentiment (frustrated customers get a +2 boost). Business impact is calculated by analyzing the email content for monetary keywords like "refund" or "charged," deadline indicators like "urgent" or "ASAP," escalation threats mentioning managers or legal action, and access issues like "can't login" or "account locked." Customer risk considers historical factors including previous complaints, open support tickets, SLA breaches, VIP status, account value, and tenure length.

These three scores combine with configurable weights (30% classification, 40% business impact, 30% customer risk) to produce a final priority score from 0-10. Additionally, the Customer Insights system can apply a priority boost of up to 5 points for customers with deteriorating relationships or high churn risk. This combined score determines both processing order and response timing - a score of 9-10 triggers a 15-minute response window, while scores below 3 allow up to 48 hours.

Response generation is policy-grounded through the RAG system, which uses hybrid search combining semantic similarity (60% weight) and keyword matching (40% weight) to find relevant policy documents. The Planner extracts specific commitments the agent can and cannot make based on these policies, preventing hallucination of timelines or promises. The Drafter then generates responses that adapt to email complexity: simple how-to questions receive concise 50-100 word answers with a direct structure, while complaints and sensitive issues get fuller 150-250 word responses including empathy, issue acknowledgment, specific action steps, and reassurance. The system explicitly avoids filler phrases and robotic language like "I will personally oversee," instead using natural alternatives like "You'll receive an update within 24 hours." All responses are validated by the Reviewer for quality, accuracy, and appropriate tone before scheduling.

---

## Quickstart

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- OpenAI API key

### Installation

```bash
# Install
cd email_automation_agent
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt

# Configure
cp .env.example .env
# Add OPENAI_API_KEY

# Run UI
streamlit run ui/streamlit_app.py
```

The application will open in your browser at `http://localhost:8501`

### Using the UI

1. **Initialize System**: Click "Initialize System" in the sidebar on first launch
2. **Demo Mode**: Try pre-loaded scenarios to see the system in action
3. **Single Email**: Enter a custom email to process
4. **Batch Processing**: Process multiple emails with parallel workers

---

## Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# Required
OPENAI_API_KEY=your-openai-api-key

# Optional - Model Configuration
MODEL_NAME=gpt-4-turbo-preview
TEMPERATURE=0.3
MAX_TOKENS=1000

# Optional - Processing Settings
MAX_REVIEW_ITERATIONS=3
MIN_QUALITY_SCORE=6.5
HUMAN_REVIEW_THRESHOLD=0.7

# Optional - RAG Settings
ENABLE_RAG=true
CHROMA_PERSIST_DIR=./data/knowledge_base
```

### Configuration Options

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | Required | Your OpenAI API key |
| `MODEL_NAME` | `gpt-4-turbo-preview` | OpenAI model to use |
| `TEMPERATURE` | `0.3` | Response creativity (0-2) |
| `MAX_TOKENS` | `1000` | Maximum response tokens |
| `MAX_REVIEW_ITERATIONS` | `3` | Max draft revision cycles |
| `MIN_QUALITY_SCORE` | `6.5` | Minimum score for approval |
| `HUMAN_REVIEW_THRESHOLD` | `0.7` | Confidence threshold for human review |
| `ENABLE_RAG` | `true` | Enable knowledge base search |

### Supported Models

- `gpt-4-turbo-preview` (recommended)
- `gpt-4`
- `gpt-3.5-turbo`
- `gpt-4o-mini`
