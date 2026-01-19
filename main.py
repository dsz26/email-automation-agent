"""
Main entry point for the Email Automation Agent System.
Can be run as CLI or programmatically.
"""
import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.schemas import SystemConfig
from models.knowledge_base import KnowledgeBaseManager, initialize_default_knowledge_base
from agents.coordinator import CoordinatorAgent
from utils.config import load_config, validate_config
from utils.email_generator import generate_mock_emails, save_emails_to_txt, load_emails_from_txt
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_system(reset_kb: bool = False):
    """
    Initialize the email automation system.
    
    Args:
        reset_kb: Whether to reset the knowledge base
        
    Returns:
        Tuple of (coordinator, kb_manager)
    """
    logger.info("Initializing Email Automation System...")
    
    # Load configuration
    config = load_config()
    validate_config(config)
    logger.info(f"Configuration loaded: Model={config.model_name}, Max Iterations={config.max_review_iterations}")
    
    # Initialize knowledge base
    kb_manager = KnowledgeBaseManager()
    
    if reset_kb or kb_manager.get_count() == 0:
        logger.info("Initializing knowledge base...")
        count = initialize_default_knowledge_base(kb_manager)
        logger.info(f"Knowledge base initialized with {count} entries")
    else:
        logger.info(f"Using existing knowledge base with {kb_manager.get_count()} entries")
    
    # Initialize coordinator
    coordinator = CoordinatorAgent(config, kb_manager)
    logger.info("Coordinator agent initialized with all sub-agents")
    
    return coordinator, kb_manager


def run_cli(args):
    """Run the system in CLI mode."""
    
    # Setup system
    coordinator, kb_manager = setup_system(reset_kb=args.reset_kb)
    
    # Load or generate emails
    if args.generate:
        logger.info(f"Generating {args.num_emails} mock emails...")
        emails = generate_mock_emails(args.num_emails, include_history=True)
        
        if args.save:
            save_emails_to_txt(emails)
            logger.info(f"Saved emails to ./data/incoming_emails/")
    else:
        logger.info("Loading emails from files...")
        emails = load_emails_from_txt()
        
        if not emails:
            logger.warning("No emails found. Generating 5 mock emails...")
            emails = generate_mock_emails(5, include_history=True)
    
    logger.info(f"Processing {len(emails)} emails...")
    
    # Process emails
    scheduled_emails = coordinator.process_batch(emails)
    
    # Display results
    print("\n" + "="*80)
    print("PROCESSING COMPLETE")
    print("="*80)
    
    stats = coordinator.get_processing_stats(scheduled_emails)
    
    print(f"\nTotal Emails Processed: {stats['total']}")
    print(f"Approved: {stats['approved']}")
    print(f"Rejected: {stats['rejected']}")
    print(f"Pending Review: {stats['pending_review']}")
    print(f"Average Quality Score: {stats['avg_quality_score']:.2f}/10")
    print(f"Average Confidence: {stats['avg_confidence']:.2%}")
    print(f"Average Business Impact: {stats['avg_business_impact']:.2f}/10")
    print(f"Average Customer Risk: {stats['avg_customer_risk']:.2f}")
    print(f"High Priority Count: {stats['high_priority_count']}")
    
    print("\n" + "="*80)
    print("SCHEDULED EMAILS (Top 5 by Priority)")
    print("="*80)
    
    for i, scheduled in enumerate(scheduled_emails[:5], 1):
        print(f"\n{i}. Email ID: {scheduled.email_id}")
        print(f"   From: {scheduled.original_email.sender}")
        print(f"   Subject: {scheduled.original_email.subject}")
        print(f"   Category: {scheduled.classification.category.value}")
        print(f"   Urgency: {scheduled.classification.urgency.value}")
        print(f"   Priority Score: {scheduled.classification.priority_score:.1f}/10")
        
        # Show planner metrics if available
        if scheduled.planner_output:
            print(f"   Business Impact: {scheduled.planner_output.business_impact_score.total_impact_score:.1f}/10")
            print(f"   Customer Risk: {scheduled.planner_output.customer_risk_score.total_risk_score}")
            print(f"   Combined Priority: {scheduled.planner_output.recommended_priority:.1f}/10")
        
        print(f"   Quality Score: {scheduled.review_result.quality_score:.1f}/10")
        print(f"   Review Iterations: {scheduled.review_result.iteration}")
        print(f"   Status: {scheduled.status.upper()}")
        print(f"   Scheduled: {scheduled.scheduled_time.strftime('%Y-%m-%d %H:%M')}")
        
        if args.verbose:
            print(f"\n   Response Preview:")
            print(f"   {scheduled.drafted_response.response_body[:200]}...")
            
            if scheduled.planner_output:
                print(f"\n   Response Intent: {scheduled.planner_output.response_intent.primary_goal}")
                print(f"   Special Handling: {', '.join(scheduled.planner_output.special_handling_notes) if scheduled.planner_output.special_handling_notes else 'None'}")
    
    print("\n" + "="*80)
    
    # Save results if requested
    if args.output:
        import json
        from datetime import datetime
        
        results = []
        for scheduled in scheduled_emails:
            result = {
                "email_id": scheduled.email_id,
                "sender": scheduled.original_email.sender,
                "subject": scheduled.original_email.subject,
                "classification": {
                    "category": scheduled.classification.category.value,
                    "urgency": scheduled.classification.urgency.value,
                    "sentiment": scheduled.classification.sentiment.value,
                    "priority_score": scheduled.classification.priority_score
                },
                "response": scheduled.drafted_response.response_body,
                "review": {
                    "approved": scheduled.review_result.approved,
                    "quality_score": scheduled.review_result.quality_score,
                    "iterations": scheduled.review_result.iteration
                },
                "status": scheduled.status,
                "scheduled_time": scheduled.scheduled_time.isoformat()
            }
            
            # Add planner data if available
            if scheduled.planner_output:
                result["planner"] = {
                    "business_impact_score": scheduled.planner_output.business_impact_score.total_impact_score,
                    "customer_risk_score": scheduled.planner_output.customer_risk_score.total_risk_score,
                    "recommended_priority": scheduled.planner_output.recommended_priority,
                    "response_intent": scheduled.planner_output.response_intent.primary_goal,
                    "special_handling": scheduled.planner_output.special_handling_notes
                }
            
            results.append(result)
        
        output_file = args.output
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {output_file}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AI-Powered Email Automation System with Planner Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with UI
  python main.py --ui
  
  # Process 10 mock emails in CLI
  python main.py --generate --num-emails 10
  
  # Process emails from files with verbose output
  python main.py --verbose
  
  # Generate and save results to JSON
  python main.py --generate --num-emails 20 --output results.json
        """
    )
    
    parser.add_argument(
        '--ui',
        action='store_true',
        help='Launch Streamlit UI (default mode)'
    )
    
    parser.add_argument(
        '--generate',
        action='store_true',
        help='Generate mock emails instead of loading from files'
    )
    
    parser.add_argument(
        '--num-emails',
        type=int,
        default=10,
        help='Number of emails to generate (default: 10)'
    )
    
    parser.add_argument(
        '--save',
        action='store_true',
        help='Save generated emails to files'
    )
    
    parser.add_argument(
        '--reset-kb',
        action='store_true',
        help='Reset knowledge base to defaults'
    )
    
    parser.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='Show detailed output'
    )
    
    parser.add_argument(
        '--output',
        '-o',
        type=str,
        help='Output file for results (JSON format)'
    )
    
    args = parser.parse_args()
    
    # Default to UI if no args provided
    if len(sys.argv) == 1 or args.ui:
        logger.info("Launching Streamlit UI...")
        import subprocess
        subprocess.run([
            sys.executable,
            "-m", "streamlit", "run",
            "ui/streamlit_app.py"
        ])
    else:
        run_cli(args)


if __name__ == "__main__":
    main()
