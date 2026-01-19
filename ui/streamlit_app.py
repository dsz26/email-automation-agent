"""
Streamlit UI for Email Automation Agent System.
Simplified interface with parallel batch processing and demo mode.
"""
import streamlit as st
import sys
from pathlib import Path
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.schemas import IncomingEmail, CustomerHistory
from models.knowledge_base import KnowledgeBaseManager, initialize_default_knowledge_base
from agents.coordinator import CoordinatorAgent
from utils.config import load_config, validate_config
from utils.email_generator import generate_mock_emails, load_emails_from_directory
from utils.demo_scenarios import (
    get_demo_scenarios, 
    get_demo_email, 
    get_all_demo_emails,
    get_scenario_names
)
from datetime import datetime
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Email Automation Agent",
    page_icon="📧",
    layout="wide"
)

# Initialize session state
if 'coordinator' not in st.session_state:
    st.session_state.coordinator = None
if 'kb_manager' not in st.session_state:
    st.session_state.kb_manager = None
if 'processed_emails' not in st.session_state:
    st.session_state.processed_emails = []
if 'system_initialized' not in st.session_state:
    st.session_state.system_initialized = False
if 'processing_time' not in st.session_state:
    st.session_state.processing_time = None


def initialize_system():
    """Initialize the email automation system."""
    try:
        config = load_config()
        validate_config(config)
        
        kb_manager = KnowledgeBaseManager()
        if kb_manager.get_count() == 0:
            initialize_default_knowledge_base(kb_manager)
        
        coordinator = CoordinatorAgent(config, kb_manager)
        
        st.session_state.coordinator = coordinator
        st.session_state.kb_manager = kb_manager
        st.session_state.system_initialized = True
        
        return True
    except Exception as e:
        st.error(f"Failed to initialize system: {str(e)}")
        return False


def main():
    st.title("📧 AI Email Automation Agent")
    st.markdown("*Multi-agent pipeline: Classifier → Planner → Drafter → Reviewer → Scheduler*")
    
    # Sidebar - simplified
    with st.sidebar:
        st.header("⚙️ Controls")
        
        if st.button("🔄 Initialize System", type="primary", use_container_width=True):
            with st.spinner("Initializing..."):
                if initialize_system():
                    st.success("System ready!")
                    st.rerun()
        
        if st.session_state.system_initialized:
            st.success("✅ System Ready")
            
            # Quick stats
            config = load_config()
            st.caption(f"Model: {config.model_name}")
            st.caption(f"Max iterations: {config.max_review_iterations}")
            
            if st.session_state.kb_manager:
                st.caption(f"KB entries: {st.session_state.kb_manager.get_count()}")
            
            st.divider()
            
            # Processing time if available
            if st.session_state.processing_time:
                st.metric("Last Batch Time", f"{st.session_state.processing_time:.1f}s")
        else:
            st.warning("⚠️ Click Initialize")
    
    # Main content
    if not st.session_state.system_initialized:
        st.info("👆 Please initialize the system using the sidebar button.")
        
        # Show feature overview
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("### 🎯 Features")
            st.markdown("""
            - Thread detection
            - Customer profiles
            - Policy grounding
            - Hybrid search
            """)
        with col2:
            st.markdown("### ⚡ Performance")
            st.markdown("""
            - Parallel batch processing
            - Up to 3x faster
            - Async support
            - Rate limit aware
            """)
        with col3:
            st.markdown("### 🛡️ Quality")
            st.markdown("""
            - Self-reflection
            - Hallucination detection
            - Placeholder detection
            - 3-iteration review
            """)
        return
    
    # Tabs - 4 tabs including Demo
    tab1, tab2, tab3, tab4 = st.tabs(["🎯 Demo Mode", "📝 Single Email", "📊 Batch Processing", "📈 Results"])
    
    # ==================== DEMO MODE TAB ====================
    with tab1:
        st.header("🎯 Demo Mode")
        st.markdown("See the system in action with pre-loaded scenarios demonstrating different email types.")
        
        scenarios = get_demo_scenarios()
        scenario_names = get_scenario_names()
        
        # Scenario selector
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Select Scenario")
            selected_scenario = st.radio(
                "Choose a demo scenario:",
                options=list(scenario_names.keys()),
                format_func=lambda x: scenario_names[x],
                label_visibility="collapsed"
            )
        
        with col2:
            if selected_scenario:
                scenario = scenarios[selected_scenario]
                
                st.subheader(scenario["name"])
                st.markdown(f"**Description:** {scenario['description']}")
                
                st.markdown("**Expected Response Elements:**")
                for exp in scenario["expected"]:
                    st.markdown(f"- ✓ {exp}")
        
        st.divider()
        
        # Show selected email
        if selected_scenario:
            demo_email = scenario["email"]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📨 Incoming Email")
                st.markdown(f"**From:** {demo_email.sender_name} <{demo_email.sender}>")
                st.markdown(f"**Subject:** {demo_email.subject}")
                st.text_area("Email Body", value=demo_email.body, height=250, disabled=True, key="demo_email_body")
                
                if demo_email.customer_history:
                    with st.expander("👤 Customer History"):
                        h = demo_email.customer_history
                        st.write(f"**Tenure:** {h.account_tenure_months} months")
                        st.write(f"**Total Spend:** ${h.total_spend:,.2f}")
                        st.write(f"**Previous Complaints:** {h.previous_complaints}")
                        st.write(f"**VIP:** {'Yes ⭐' if h.is_vip else 'No'}")
            
            with col2:
                st.subheader("🤖 AI Response")
                
                if st.button("▶️ Process This Email", type="primary", use_container_width=True, key="demo_process"):
                    start_time = time.time()
                    
                    with st.spinner("Processing through agent pipeline..."):
                        try:
                            scheduled = st.session_state.coordinator.process_email(demo_email)
                            elapsed = time.time() - start_time
                            st.session_state.processed_emails.append(scheduled)
                            
                            st.success(f"✅ Processed in {elapsed:.1f}s")
                            
                            # Metrics row
                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric("Category", scheduled.classification.category.value)
                            m2.metric("Urgency", scheduled.classification.urgency.value)
                            m3.metric("Quality", f"{scheduled.review_result.quality_score:.1f}/10")
                            m4.metric("Iterations", scheduled.review_result.iteration)
                            
                            # Generated response
                            st.text_area("Generated Response", value=scheduled.drafted_response.response_body, 
                                        height=250, disabled=True, key="demo_response")
                            
                            # Analysis expander
                            with st.expander("📊 Detailed Analysis"):
                                st.json({
                                    "classification": {
                                        "category": scheduled.classification.category.value,
                                        "urgency": scheduled.classification.urgency.value,
                                        "sentiment": scheduled.classification.sentiment.value,
                                        "key_issues": scheduled.classification.key_issues
                                    },
                                    "planner": {
                                        "intent": scheduled.planner_output.response_intent.intent_type.value if scheduled.planner_output else "N/A",
                                        "business_impact": scheduled.planner_output.business_impact_score.total_impact_score if scheduled.planner_output else 0,
                                        "customer_risk": scheduled.planner_output.customer_risk_score.total_risk_score if scheduled.planner_output else 0,
                                        "requires_escalation": scheduled.planner_output.requires_escalation if scheduled.planner_output else False,
                                        "escalation_team": scheduled.planner_output.escalation_team if scheduled.planner_output else None
                                    },
                                    "review": {
                                        "quality_score": scheduled.review_result.quality_score,
                                        "approved": scheduled.review_result.approved,
                                        "iterations": scheduled.review_result.iteration
                                    }
                                })
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
        
        st.divider()
        
        # Process all demos button
        st.subheader("🚀 Run All Demo Scenarios")
        st.markdown("Process all 6 demo scenarios at once to see how the system handles different email types.")
        
        if st.button("▶️ Process All Demos", type="secondary", use_container_width=True):
            all_demo_emails = get_all_demo_emails()
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            start_time = time.time()
            results = []
            
            for i, email in enumerate(all_demo_emails):
                status_text.text(f"Processing {i+1}/{len(all_demo_emails)}: {email.subject[:40]}...")
                progress_bar.progress((i + 1) / len(all_demo_emails))
                
                try:
                    scheduled = st.session_state.coordinator.process_email(email)
                    results.append(scheduled)
                    st.session_state.processed_emails.append(scheduled)
                except Exception as e:
                    st.warning(f"Failed to process {email.email_id}: {e}")
            
            elapsed = time.time() - start_time
            st.success(f"✅ Processed {len(results)} emails in {elapsed:.1f}s")
            
            # Show summary table
            if results:
                data = []
                for r in results:
                    data.append({
                        "Scenario": r.original_email.subject[:30] + "...",
                        "Category": r.classification.category.value,
                        "Urgency": r.classification.urgency.value,
                        "Quality": f"{r.review_result.quality_score:.1f}",
                        "Escalated": "Yes" if (r.planner_output and r.planner_output.requires_escalation) else "No"
                    })
                st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)
    
    # ==================== SINGLE EMAIL TAB ====================
    with tab2:
        st.header("Process Single Email")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            sender_email = st.text_input("Sender Email", value="customer@example.com")
            sender_name = st.text_input("Sender Name", value="", placeholder="Optional")
            subject = st.text_input("Subject", value="", placeholder="Email subject")
            body = st.text_area("Email Body", height=200, placeholder="Enter the customer email content here...")
        
        with col2:
            st.subheader("Options")
            include_history = st.checkbox("Include customer history", value=False)
            
            if include_history:
                prev_complaints = st.number_input("Previous Complaints", 0, 10, 0)
                open_tickets = st.number_input("Open Tickets", 0, 10, 0)
                is_vip = st.checkbox("VIP Customer", value=False)
        
        if st.button("🚀 Process Email", type="primary", use_container_width=True):
            if not body.strip():
                st.error("Please enter email body")
            else:
                customer_history = None
                if include_history:
                    customer_history = CustomerHistory(
                        customer_id=f"cust_{datetime.now().strftime('%Y%m%d%H%M%S')}",
                        previous_complaints=prev_complaints,
                        open_tickets=open_tickets,
                        is_vip=is_vip
                    )
                
                email = IncomingEmail(
                    email_id=f"email_{datetime.now().strftime('%Y%m%d%H%M%S')}",
                    sender=sender_email,
                    sender_name=sender_name if sender_name else None,
                    subject=subject,
                    body=body,
                    customer_history=customer_history
                )
                
                start_time = time.time()
                with st.spinner("Processing..."):
                    try:
                        scheduled = st.session_state.coordinator.process_email(email)
                        st.session_state.processed_emails.append(scheduled)
                        elapsed = time.time() - start_time
                        
                        st.success(f"✅ Processed in {elapsed:.1f}s")
                        
                        # Show result summary
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("Category", scheduled.classification.category.value)
                        col2.metric("Urgency", scheduled.classification.urgency.value)
                        col3.metric("Quality", f"{scheduled.review_result.quality_score:.1f}/10")
                        col4.metric("Iterations", scheduled.review_result.iteration)
                        
                        # Show response
                        st.subheader("Generated Response")
                        st.text_area("Response", value=scheduled.drafted_response.response_body, 
                                    height=300, disabled=True, key="single_response")
                        
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
    
    # ==================== BATCH PROCESSING TAB ====================
    with tab3:
        st.header("Batch Processing")
        st.markdown("Process multiple emails in parallel for faster throughput.")
        
        # Two processing modes
        process_mode = st.radio(
            "Processing Mode",
            ["Generate Mock Emails", "Upload Email Files (.eml/.txt)"],
            horizontal=True
        )
        
        if process_mode == "Generate Mock Emails":
            col1, col2 = st.columns(2)
            
            with col1:
                num_emails = st.slider("Number of emails", 1, 20, 5)
                max_workers = st.slider("Parallel workers", 1, 5, 3, 
                                       help="Higher = faster but may hit rate limits")
            
            with col2:
                include_history_batch = st.checkbox("Include customer history", value=True, key="batch_history")
                st.info(f"💡 {num_emails} emails × ~{3/max_workers:.1f}s each ≈ {num_emails * 3 / max_workers:.0f}s total")
            
            if st.button("🚀 Process Batch", type="primary", use_container_width=True):
                with st.spinner(f"Generating {num_emails} emails..."):
                    emails = generate_mock_emails(num_emails, include_history=include_history_batch)
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                time_text = st.empty()
                
                start_time = time.time()
                
                def update_progress(current, total, status):
                    progress_bar.progress(current / total)
                    status_text.text(f"[{current}/{total}] {status}")
                    elapsed = time.time() - start_time
                    time_text.text(f"Elapsed: {elapsed:.1f}s")
                
                try:
                    # Use parallel batch processing
                    scheduled_emails = st.session_state.coordinator.process_emails_batch(
                        emails=emails,
                        max_workers=max_workers,
                        progress_callback=update_progress
                    )
                    
                    elapsed = time.time() - start_time
                    st.session_state.processing_time = elapsed
                    st.session_state.processed_emails.extend(scheduled_emails)
                    
                    progress_bar.progress(1.0)
                    status_text.text("Complete!")
                    
                    # Show summary
                    st.success(f"✅ Processed {num_emails} emails in {elapsed:.1f}s ({elapsed/num_emails:.1f}s/email)")
                    
                    stats = st.session_state.coordinator.get_processing_stats(scheduled_emails)
                    
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Total", stats['total'])
                    col2.metric("Approved", stats['approved'])
                    col3.metric("Avg Quality", f"{stats['avg_quality_score']:.1f}")
                    col4.metric("Avg Biz Impact", f"{stats['avg_business_impact']:.1f}")
                    
                except Exception as e:
                    st.error(f"Batch processing error: {str(e)}")
        
        else:  # Upload Email Files
            st.markdown("**Upload .eml or .txt email files** (supports RFC 822 format)")
            
            uploaded_files = st.file_uploader(
                "Choose email files",
                type=['eml', 'txt'],
                accept_multiple_files=True,
                help="Upload .eml (RFC 822) or .txt email files"
            )
            
            if uploaded_files:
                st.info(f"📁 {len(uploaded_files)} file(s) selected")
                
                max_workers_upload = st.slider("Parallel workers", 1, 5, 3, key="upload_workers")
                
                if st.button("🚀 Process Uploaded Files", type="primary", use_container_width=True):
                    from utils.email_generator import parse_eml_file, parse_txt_file
                    import tempfile
                    import os
                    
                    emails = []
                    
                    # Parse uploaded files
                    with st.spinner("Parsing email files..."):
                        for uploaded_file in uploaded_files:
                            # Save to temp file
                            with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded_file.name) as tmp:
                                tmp.write(uploaded_file.getvalue())
                                tmp_path = tmp.name
                            
                            try:
                                if uploaded_file.name.endswith('.eml'):
                                    email = parse_eml_file(tmp_path)
                                else:
                                    email = parse_txt_file(tmp_path)
                                
                                if email:
                                    emails.append(email)
                            finally:
                                os.unlink(tmp_path)
                    
                    if not emails:
                        st.error("No valid emails could be parsed from uploaded files")
                    else:
                        st.success(f"Parsed {len(emails)} emails successfully")
                        
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        start_time = time.time()
                        
                        def update_progress_upload(current, total, status):
                            progress_bar.progress(current / total)
                            status_text.text(f"[{current}/{total}] {status}")
                        
                        try:
                            scheduled_emails = st.session_state.coordinator.process_emails_batch(
                                emails=emails,
                                max_workers=max_workers_upload,
                                progress_callback=update_progress_upload
                            )
                            
                            elapsed = time.time() - start_time
                            st.session_state.processing_time = elapsed
                            st.session_state.processed_emails.extend(scheduled_emails)
                            
                            st.success(f"✅ Processed {len(emails)} uploaded emails in {elapsed:.1f}s")
                            
                            stats = st.session_state.coordinator.get_processing_stats(scheduled_emails)
                            
                            col1, col2, col3, col4 = st.columns(4)
                            col1.metric("Total", stats['total'])
                            col2.metric("Approved", stats['approved'])
                            col3.metric("Avg Quality", f"{stats['avg_quality_score']:.1f}")
                            col4.metric("Avg Biz Impact", f"{stats['avg_business_impact']:.1f}")
                            
                        except Exception as e:
                            st.error(f"Processing error: {str(e)}")
    
    # ==================== RESULTS TAB ====================
    with tab4:
        st.header("Results")
        
        if not st.session_state.processed_emails:
            st.info("No emails processed yet.")
        else:
            # Summary metrics
            stats = st.session_state.coordinator.get_processing_stats(st.session_state.processed_emails)
            
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Total", stats['total'])
            col2.metric("Approved", stats['approved'])
            col3.metric("High Priority", stats['high_priority_count'])
            col4.metric("Avg Quality", f"{stats['avg_quality_score']:.1f}/10")
            col5.metric("Escalated", stats['escalated_count'])
            
            st.divider()
            
            # Results table
            data = []
            for email in st.session_state.processed_emails:
                row = {
                    "ID": email.email_id,
                    "Subject": email.original_email.subject[:40] + "..." if len(email.original_email.subject) > 40 else email.original_email.subject,
                    "Category": email.classification.category.value,
                    "Urgency": email.classification.urgency.value,
                    "Quality": f"{email.review_result.quality_score:.1f}",
                    "Iterations": email.review_result.iteration,
                    "Status": email.status
                }
                
                if email.planner_output:
                    row["Biz Impact"] = f"{email.planner_output.business_impact_score.total_impact_score:.1f}"
                else:
                    row["Biz Impact"] = "N/A"
                
                data.append(row)
            
            df = pd.DataFrame(data)
            st.dataframe(df, use_container_width=True, hide_index=True)
            
            # Email detail expander
            st.divider()
            st.subheader("Email Details")
            
            email_options = {
                f"{e.email_id} - {e.original_email.subject[:30]}...": i 
                for i, e in enumerate(st.session_state.processed_emails)
            }
            
            selected = st.selectbox("Select email", options=list(email_options.keys()))
            
            if selected:
                idx = email_options[selected]
                email = st.session_state.processed_emails[idx]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Original Email**")
                    st.text_area("Original Email Body", value=email.original_email.body, height=200, 
                                disabled=True, key=f"orig_{idx}", label_visibility="collapsed")
                
                with col2:
                    st.markdown("**Generated Response**")
                    st.text_area("Generated Response", value=email.drafted_response.response_body, height=200, 
                                disabled=True, key=f"resp_{idx}", label_visibility="collapsed")
                
                # Details expander
                with st.expander("📊 Full Details"):
                    st.json({
                        "classification": {
                            "category": email.classification.category.value,
                            "urgency": email.classification.urgency.value,
                            "sentiment": email.classification.sentiment.value,
                            "key_issues": email.classification.key_issues
                        },
                        "planner": {
                            "intent": email.planner_output.response_intent.intent_type.value if email.planner_output else "N/A",
                            "business_impact": email.planner_output.business_impact_score.total_impact_score if email.planner_output else 0,
                            "requires_escalation": email.planner_output.requires_escalation if email.planner_output else False
                        },
                        "review": {
                            "quality_score": email.review_result.quality_score,
                            "iterations": email.review_result.iteration,
                            "approved": email.review_result.approved,
                            "issues_found": email.review_result.issues_found
                        }
                    })
            
            # Clear button
            st.divider()
            if st.button("🗑️ Clear All Results", type="secondary"):
                st.session_state.processed_emails = []
                st.session_state.processing_time = None
                st.rerun()


if __name__ == "__main__":
    main()
