"""
RAG (Retrieval-Augmented Generation) knowledge base manager using ChromaDB.
Includes: FAQ knowledge base, Policy documents, Customer conversation history,
Customer profiles, Email threads, and Human feedback.
Features: Hybrid search (semantic + keyword).
"""
import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict, Optional, Any, Tuple
import json
import os
import re
from datetime import datetime
from models.schemas import (
    KnowledgeBaseEntry, EmailCategory, PolicyDocument,
    CustomerConversationHistory, ConversationEntry, SentimentType, ResolutionStatus,
    CustomerProfile, CustomerTier, CommunicationStyle,
    EmailThread, HumanFeedback
)


class KnowledgeBaseManager:
    """
    Manages company knowledge base for RAG with ChromaDB.
    
    Collections:
    1. email_knowledge_base - FAQs and general knowledge
    2. policy_documents - Company policies, SLAs, procedures
    3. customer_history - Customer conversation history
    4. customer_profiles - Enhanced customer profiles
    5. email_threads - Email conversation threads
    6. human_feedback - Feedback for learning
    
    Features:
    - Hybrid search (semantic + keyword)
    - Source attribution
    """
    
    def __init__(self, persist_directory: str = "./data/knowledge_base"):
        self.persist_directory = persist_directory
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Use OpenAI embeddings
        self.embedding_function = embedding_functions.OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY"),
            model_name="text-embedding-3-small"
        )
        
        # Initialize all collections
        self._init_faq_collection()
        self._init_policy_collection()
        self._init_customer_history_collection()
        self._init_customer_profile_collection()
        self._init_thread_collection()
        self._init_feedback_collection()
    
    def _init_faq_collection(self):
        """Initialize FAQ knowledge base collection."""
        try:
            self.faq_collection = self.client.get_collection(
                name="email_knowledge_base",
                embedding_function=self.embedding_function
            )
        except:
            self.faq_collection = self.client.create_collection(
                name="email_knowledge_base",
                embedding_function=self.embedding_function,
                metadata={"description": "Customer support FAQ knowledge base"}
            )
        # Alias for backward compatibility
        self.collection = self.faq_collection
    
    def _init_policy_collection(self):
        """Initialize policy documents collection."""
        try:
            self.policy_collection = self.client.get_collection(
                name="policy_documents",
                embedding_function=self.embedding_function
            )
        except:
            self.policy_collection = self.client.create_collection(
                name="policy_documents",
                embedding_function=self.embedding_function,
                metadata={"description": "Company policies, SLAs, and procedures"}
            )
    
    def _init_customer_history_collection(self):
        """Initialize customer conversation history collection."""
        try:
            self.customer_history_collection = self.client.get_collection(
                name="customer_history",
                embedding_function=self.embedding_function
            )
        except:
            self.customer_history_collection = self.client.create_collection(
                name="customer_history",
                embedding_function=self.embedding_function,
                metadata={"description": "Customer conversation history and summaries"}
            )
    
    def _init_customer_profile_collection(self):
        """Initialize customer profiles collection."""
        try:
            self.customer_profile_collection = self.client.get_collection(
                name="customer_profiles",
                embedding_function=self.embedding_function
            )
        except:
            self.customer_profile_collection = self.client.create_collection(
                name="customer_profiles",
                embedding_function=self.embedding_function,
                metadata={"description": "Enhanced customer profiles for personalization"}
            )
    
    def _init_thread_collection(self):
        """Initialize email threads collection."""
        try:
            self.thread_collection = self.client.get_collection(
                name="email_threads",
                embedding_function=self.embedding_function
            )
        except:
            self.thread_collection = self.client.create_collection(
                name="email_threads",
                embedding_function=self.embedding_function,
                metadata={"description": "Email conversation threads"}
            )
    
    def _init_feedback_collection(self):
        """Initialize human feedback collection."""
        try:
            self.feedback_collection = self.client.get_collection(
                name="human_feedback",
                embedding_function=self.embedding_function
            )
        except:
            self.feedback_collection = self.client.create_collection(
                name="human_feedback",
                embedding_function=self.embedding_function,
                metadata={"description": "Human feedback for learning"}
            )
    
    # ==================== HYBRID SEARCH ====================
    
    def _keyword_match_score(self, query: str, document: str, keywords: List[str]) -> float:
        """Calculate keyword match score for hybrid search."""
        query_lower = query.lower()
        doc_lower = document.lower()
        
        score = 0.0
        query_words = set(re.findall(r'\w+', query_lower))
        
        # Check keyword matches
        for keyword in keywords:
            if keyword.lower() in query_lower:
                score += 2.0
        
        # Check direct word overlap
        doc_words = set(re.findall(r'\w+', doc_lower))
        overlap = query_words.intersection(doc_words)
        score += len(overlap) * 0.5
        
        return score
    
    def hybrid_search_policies(
        self,
        query: str,
        n_results: int = 5,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search combining semantic and keyword matching.
        
        Args:
            query: Search query
            n_results: Number of results to return
            semantic_weight: Weight for semantic similarity (0-1)
            keyword_weight: Weight for keyword matching (0-1)
            
        Returns:
            List of policies with combined scores and source attribution
        """
        # Get more results than needed for re-ranking
        initial_results = self.policy_collection.query(
            query_texts=[query],
            n_results=min(n_results * 2, 10),
            include=["documents", "metadatas", "distances"]
        )
        
        if not initial_results or not initial_results['documents'] or not initial_results['documents'][0]:
            return []
        
        # Calculate hybrid scores
        scored_results = []
        for i, doc in enumerate(initial_results['documents'][0]):
            meta = initial_results['metadatas'][0][i] if initial_results['metadatas'] else {}
            distance = initial_results['distances'][0][i] if initial_results['distances'] else 1.0
            
            # Semantic score (convert distance to similarity)
            semantic_score = 1.0 / (1.0 + distance)
            
            # Keyword score
            keywords = meta.get('keywords', '').split(',')
            keyword_score = self._keyword_match_score(query, doc, keywords)
            # Normalize keyword score
            keyword_score = min(1.0, keyword_score / 5.0)
            
            # Combined score
            combined_score = (semantic_weight * semantic_score) + (keyword_weight * keyword_score)
            
            scored_results.append({
                'content': doc,
                'title': meta.get('title', ''),
                'doc_id': meta.get('doc_id', f'policy_{i}'),
                'doc_type': meta.get('doc_type', ''),
                'department': meta.get('department', ''),
                'sla_hours': meta.get('sla_hours', -1),
                'can_promise': json.loads(meta.get('can_promise', '[]')),
                'cannot_promise': json.loads(meta.get('cannot_promise', '[]')),
                'escalation_team': meta.get('escalation_team', ''),
                'semantic_score': semantic_score,
                'keyword_score': keyword_score,
                'combined_score': combined_score
            })
        
        # Sort by combined score and return top n
        scored_results.sort(key=lambda x: x['combined_score'], reverse=True)
        return scored_results[:n_results]
    
    # ==================== FAQ Methods ====================
    
    def add_entry(self, entry: KnowledgeBaseEntry):
        """Add a FAQ knowledge base entry."""
        self.faq_collection.add(
            documents=[f"{entry.question}\n{entry.answer}"],
            metadatas=[{
                "category": entry.category.value,
                "keywords": ",".join(entry.keywords),
                "confidence": entry.confidence,
                "entry_type": "faq"
            }],
            ids=[entry.entry_id]
        )
    
    def add_entries_batch(self, entries: List[KnowledgeBaseEntry]):
        """Add multiple FAQ entries at once."""
        if not entries:
            return
        
        self.faq_collection.add(
            documents=[f"{e.question}\n{e.answer}" for e in entries],
            metadatas=[{
                "category": e.category.value,
                "keywords": ",".join(e.keywords),
                "confidence": e.confidence,
                "entry_type": "faq"
            } for e in entries],
            ids=[e.entry_id for e in entries]
        )
    
    def search_relevant_context(
        self,
        query: str,
        category: Optional[EmailCategory] = None,
        n_results: int = 3
    ) -> List[str]:
        """Search for relevant FAQ context."""
        where_filter = None
        if category:
            where_filter = {"category": category.value}
        
        results = self.faq_collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filter
        )
        
        if results and results['documents']:
            return results['documents'][0]
        return []
    
    def get_count(self) -> int:
        """Get total number of FAQ entries."""
        return self.faq_collection.count()
    
    def clear(self):
        """Clear all FAQ entries."""
        self.client.delete_collection("email_knowledge_base")
        self._init_faq_collection()
    
    # ==================== Policy Document Methods ====================
    
    def add_policy_document(self, policy: PolicyDocument):
        """Add a policy document."""
        metadata = {
            "doc_type": policy.doc_type,
            "title": policy.title,
            "department": policy.department,
            "keywords": ",".join(policy.keywords),
            "sla_hours": policy.sla_hours if policy.sla_hours else -1,
            "can_promise": json.dumps(policy.can_promise),
            "cannot_promise": json.dumps(policy.cannot_promise),
            "escalation_team": policy.escalation_team if policy.escalation_team else ""
        }
        
        self.policy_collection.add(
            documents=[f"[{policy.doc_type.upper()}] {policy.title}\n\n{policy.content}"],
            metadatas=[metadata],
            ids=[policy.doc_id]
        )
    
    def add_policy_documents_batch(self, policies: List[PolicyDocument]):
        """Add multiple policy documents at once."""
        if not policies:
            return
        
        documents = []
        metadatas = []
        ids = []
        
        for policy in policies:
            documents.append(f"[{policy.doc_type.upper()}] {policy.title}\n\n{policy.content}")
            metadatas.append({
                "doc_type": policy.doc_type,
                "title": policy.title,
                "department": policy.department,
                "keywords": ",".join(policy.keywords),
                "sla_hours": policy.sla_hours if policy.sla_hours else -1,
                "can_promise": json.dumps(policy.can_promise),
                "cannot_promise": json.dumps(policy.cannot_promise),
                "escalation_team": policy.escalation_team if policy.escalation_team else ""
            })
            ids.append(policy.doc_id)
        
        self.policy_collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
    
    def search_relevant_policies(
        self,
        query: str,
        doc_type: Optional[str] = None,
        department: Optional[str] = None,
        n_results: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant policy documents.
        
        Returns list of dicts with content, title, doc_type, sla_hours, 
        can_promise, cannot_promise, escalation_team
        """
        where_filter = None
        if doc_type and department:
            where_filter = {"$and": [{"doc_type": doc_type}, {"department": department}]}
        elif doc_type:
            where_filter = {"doc_type": doc_type}
        elif department:
            where_filter = {"department": department}
        
        results = self.policy_collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filter
        )
        
        policies = []
        if results and results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                meta = results['metadatas'][0][i] if results['metadatas'] else {}
                policies.append({
                    'content': doc,
                    'title': meta.get('title', ''),
                    'doc_type': meta.get('doc_type', ''),
                    'department': meta.get('department', ''),
                    'sla_hours': meta.get('sla_hours', -1),
                    'can_promise': json.loads(meta.get('can_promise', '[]')),
                    'cannot_promise': json.loads(meta.get('cannot_promise', '[]')),
                    'escalation_team': meta.get('escalation_team', '')
                })
        
        return policies
    
    def get_policy_count(self) -> int:
        """Get total number of policy documents."""
        return self.policy_collection.count()
    
    def clear_policies(self):
        """Clear all policy documents."""
        self.client.delete_collection("policy_documents")
        self._init_policy_collection()
    
    # ==================== Customer History Methods ====================
    
    def get_customer_history(self, customer_email: str) -> Optional[CustomerConversationHistory]:
        """Retrieve conversation history for a customer by email."""
        try:
            results = self.customer_history_collection.get(
                ids=[customer_email],
                include=["documents", "metadatas"]
            )
            
            if results and results['documents'] and results['documents'][0]:
                history_data = json.loads(results['documents'][0])
                
                conversations = []
                for conv in history_data.get('conversations', []):
                    conversations.append(ConversationEntry(
                        timestamp=datetime.fromisoformat(conv['timestamp']),
                        email_id=conv['email_id'],
                        direction=conv['direction'],
                        subject=conv['subject'],
                        summary=conv['summary'],
                        sentiment=SentimentType(conv['sentiment']) if conv.get('sentiment') else None,
                        category=EmailCategory(conv['category']) if conv.get('category') else None,
                        resolution_status=ResolutionStatus(conv.get('resolution_status', 'open')),
                        key_issues=conv.get('key_issues', []),
                        action_taken=conv.get('action_taken', '')
                    ))
                
                return CustomerConversationHistory(
                    customer_email=customer_email,
                    customer_name=history_data.get('customer_name'),
                    first_contact=datetime.fromisoformat(history_data['first_contact']),
                    last_contact=datetime.fromisoformat(history_data['last_contact']),
                    total_interactions=history_data.get('total_interactions', 0),
                    conversations=conversations,
                    sentiment_history=[SentimentType(s) for s in history_data.get('sentiment_history', [])],
                    average_sentiment=history_data.get('average_sentiment', 'neutral'),
                    open_issues=history_data.get('open_issues', []),
                    resolved_issues=history_data.get('resolved_issues', []),
                    overall_summary=history_data.get('overall_summary', 'First contact with customer'),
                    is_repeat_customer=history_data.get('is_repeat_customer', False),
                    escalation_history=history_data.get('escalation_history', 0),
                    satisfaction_trend=history_data.get('satisfaction_trend', 'unknown')
                )
        except Exception:
            pass
        
        return None
    
    def save_customer_history(self, history: CustomerConversationHistory):
        """Save or update customer conversation history."""
        history_data = {
            'customer_email': history.customer_email,
            'customer_name': history.customer_name,
            'first_contact': history.first_contact.isoformat(),
            'last_contact': history.last_contact.isoformat(),
            'total_interactions': history.total_interactions,
            'conversations': [
                {
                    'timestamp': conv.timestamp.isoformat(),
                    'email_id': conv.email_id,
                    'direction': conv.direction,
                    'subject': conv.subject,
                    'summary': conv.summary,
                    'sentiment': conv.sentiment.value if conv.sentiment else None,
                    'category': conv.category.value if conv.category else None,
                    'resolution_status': conv.resolution_status.value,
                    'key_issues': conv.key_issues,
                    'action_taken': conv.action_taken
                }
                for conv in history.conversations
            ],
            'sentiment_history': [s.value for s in history.sentiment_history],
            'average_sentiment': history.average_sentiment,
            'open_issues': history.open_issues,
            'resolved_issues': history.resolved_issues,
            'overall_summary': history.overall_summary,
            'is_repeat_customer': history.is_repeat_customer,
            'escalation_history': history.escalation_history,
            'satisfaction_trend': history.satisfaction_trend
        }
        
        try:
            existing = self.customer_history_collection.get(ids=[history.customer_email])
            if existing and existing['ids']:
                self.customer_history_collection.update(
                    ids=[history.customer_email],
                    documents=[json.dumps(history_data)],
                    metadatas=[{
                        'total_interactions': history.total_interactions,
                        'is_repeat_customer': history.is_repeat_customer,
                        'satisfaction_trend': history.satisfaction_trend,
                        'last_contact': history.last_contact.isoformat()
                    }]
                )
            else:
                raise Exception("Not found")
        except:
            self.customer_history_collection.add(
                ids=[history.customer_email],
                documents=[json.dumps(history_data)],
                metadatas=[{
                    'total_interactions': history.total_interactions,
                    'is_repeat_customer': history.is_repeat_customer,
                    'satisfaction_trend': history.satisfaction_trend,
                    'last_contact': history.last_contact.isoformat()
                }]
            )
    
    def add_conversation_to_history(
        self,
        customer_email: str,
        customer_name: Optional[str],
        entry: ConversationEntry
    ) -> CustomerConversationHistory:
        """Add a new conversation entry to customer history."""
        history = self.get_customer_history(customer_email)
        
        if history is None:
            history = CustomerConversationHistory(
                customer_email=customer_email,
                customer_name=customer_name,
                first_contact=datetime.now(),
                last_contact=datetime.now(),
                total_interactions=0,
                conversations=[],
                overall_summary="First contact with customer"
            )
        
        history.conversations.append(entry)
        history.total_interactions += 1
        history.last_contact = datetime.now()
        history.is_repeat_customer = history.total_interactions > 1
        
        if entry.sentiment:
            history.sentiment_history.append(entry.sentiment)
            sentiment_values = {
                SentimentType.POSITIVE: 3,
                SentimentType.NEUTRAL: 2,
                SentimentType.NEGATIVE: 1,
                SentimentType.FRUSTRATED: 0
            }
            avg_val = sum(sentiment_values.get(s, 2) for s in history.sentiment_history) / len(history.sentiment_history)
            if avg_val >= 2.5:
                history.average_sentiment = "positive"
            elif avg_val >= 1.5:
                history.average_sentiment = "neutral"
            else:
                history.average_sentiment = "negative"
            
            if len(history.sentiment_history) >= 2:
                recent = history.sentiment_history[-2:]
                recent_avg = sum(sentiment_values.get(s, 2) for s in recent) / 2
                if recent_avg > avg_val:
                    history.satisfaction_trend = "improving"
                elif recent_avg < avg_val:
                    history.satisfaction_trend = "declining"
                else:
                    history.satisfaction_trend = "stable"
        
        if entry.key_issues:
            for issue in entry.key_issues:
                if issue not in history.open_issues and issue not in history.resolved_issues:
                    history.open_issues.append(issue)
        
        if entry.resolution_status == ResolutionStatus.RESOLVED:
            for issue in entry.key_issues:
                if issue in history.open_issues:
                    history.open_issues.remove(issue)
                    if issue not in history.resolved_issues:
                        history.resolved_issues.append(issue)
        
        self.save_customer_history(history)
        return history
    
    def get_customer_history_count(self) -> int:
        """Get total number of customers with history."""
        return self.customer_history_collection.count()
    
    def clear_customer_history(self):
        """Clear all customer history."""
        self.client.delete_collection("customer_history")
        self._init_customer_history_collection()
    
    # ==================== Customer Profile Methods ====================
    
    def get_customer_profile(self, customer_email: str) -> Optional[CustomerProfile]:
        """Retrieve customer profile by email."""
        try:
            results = self.customer_profile_collection.get(
                ids=[customer_email],
                include=["documents", "metadatas"]
            )
            
            if results and results['documents'] and results['documents'][0]:
                profile_data = json.loads(results['documents'][0])
                
                return CustomerProfile(
                    customer_email=customer_email,
                    customer_name=profile_data.get('customer_name'),
                    tier=CustomerTier(profile_data.get('tier', 'free')),
                    account_value=profile_data.get('account_value', 0.0),
                    preferred_style=CommunicationStyle(profile_data.get('preferred_style', 'friendly')),
                    preferred_language=profile_data.get('preferred_language', 'en'),
                    timezone=profile_data.get('timezone'),
                    successful_resolutions=profile_data.get('successful_resolutions', []),
                    failed_resolutions=profile_data.get('failed_resolutions', []),
                    avg_response_time_hours=profile_data.get('avg_response_time_hours', 24.0),
                    prefers_phone=profile_data.get('prefers_phone', False),
                    prefers_email=profile_data.get('prefers_email', True),
                    special_notes=profile_data.get('special_notes', []),
                    created_at=datetime.fromisoformat(profile_data.get('created_at', datetime.now().isoformat())),
                    updated_at=datetime.fromisoformat(profile_data.get('updated_at', datetime.now().isoformat()))
                )
        except Exception:
            pass
        return None
    
    def save_customer_profile(self, profile: CustomerProfile):
        """Save or update customer profile."""
        profile.updated_at = datetime.now()
        
        profile_data = {
            'customer_email': profile.customer_email,
            'customer_name': profile.customer_name,
            'tier': profile.tier.value,
            'account_value': profile.account_value,
            'preferred_style': profile.preferred_style.value,
            'preferred_language': profile.preferred_language,
            'timezone': profile.timezone,
            'successful_resolutions': profile.successful_resolutions,
            'failed_resolutions': profile.failed_resolutions,
            'avg_response_time_hours': profile.avg_response_time_hours,
            'prefers_phone': profile.prefers_phone,
            'prefers_email': profile.prefers_email,
            'special_notes': profile.special_notes,
            'created_at': profile.created_at.isoformat(),
            'updated_at': profile.updated_at.isoformat()
        }
        
        try:
            existing = self.customer_profile_collection.get(ids=[profile.customer_email])
            if existing and existing['ids']:
                self.customer_profile_collection.update(
                    ids=[profile.customer_email],
                    documents=[json.dumps(profile_data)],
                    metadatas=[{
                        'tier': profile.tier.value,
                        'preferred_style': profile.preferred_style.value,
                        'timezone': profile.timezone or ''
                    }]
                )
            else:
                raise Exception("Not found")
        except:
            self.customer_profile_collection.add(
                ids=[profile.customer_email],
                documents=[json.dumps(profile_data)],
                metadatas=[{
                    'tier': profile.tier.value,
                    'preferred_style': profile.preferred_style.value,
                    'timezone': profile.timezone or ''
                }]
            )
    
    def update_customer_resolution_pattern(
        self,
        customer_email: str,
        resolution: str,
        was_successful: bool
    ):
        """Update what resolutions worked/didn't work for a customer."""
        profile = self.get_customer_profile(customer_email)
        if not profile:
            profile = CustomerProfile(customer_email=customer_email)
        
        if was_successful:
            if resolution not in profile.successful_resolutions:
                profile.successful_resolutions.append(resolution)
            if resolution in profile.failed_resolutions:
                profile.failed_resolutions.remove(resolution)
        else:
            if resolution not in profile.failed_resolutions:
                profile.failed_resolutions.append(resolution)
        
        self.save_customer_profile(profile)
    
    def learn_communication_style(
        self,
        customer_email: str,
        detected_style: CommunicationStyle
    ):
        """Learn customer's preferred communication style from their emails."""
        profile = self.get_customer_profile(customer_email)
        if not profile:
            profile = CustomerProfile(customer_email=customer_email)
        
        profile.preferred_style = detected_style
        self.save_customer_profile(profile)
    
    # ==================== Email Thread Methods ====================
    
    def get_thread(self, thread_id: str) -> Optional[EmailThread]:
        """Retrieve email thread by ID."""
        try:
            results = self.thread_collection.get(
                ids=[thread_id],
                include=["documents", "metadatas"]
            )
            
            if results and results['documents'] and results['documents'][0]:
                thread_data = json.loads(results['documents'][0])
                
                return EmailThread(
                    thread_id=thread_id,
                    subject_root=thread_data.get('subject_root', ''),
                    customer_email=thread_data.get('customer_email', ''),
                    email_ids=thread_data.get('email_ids', []),
                    started_at=datetime.fromisoformat(thread_data.get('started_at', datetime.now().isoformat())),
                    last_activity=datetime.fromisoformat(thread_data.get('last_activity', datetime.now().isoformat())),
                    status=ResolutionStatus(thread_data.get('status', 'open')),
                    original_issue=thread_data.get('original_issue', ''),
                    current_state=thread_data.get('current_state', ''),
                    pending_actions=thread_data.get('pending_actions', []),
                    summary=thread_data.get('summary', '')
                )
        except Exception:
            pass
        return None
    
    def find_thread_by_subject(self, subject: str, customer_email: str) -> Optional[EmailThread]:
        """Find thread by subject line and customer email."""
        # Normalize subject (remove RE:, FW:, etc.)
        normalized = self._normalize_subject(subject)
        thread_id = f"{customer_email}:{normalized}"
        return self.get_thread(thread_id)
    
    def _normalize_subject(self, subject: str) -> str:
        """Remove RE:, FW:, etc. from subject."""
        patterns = [r'^re:\s*', r'^fw:\s*', r'^fwd:\s*', r'^\[.*?\]\s*']
        normalized = subject.lower().strip()
        for pattern in patterns:
            normalized = re.sub(pattern, '', normalized, flags=re.IGNORECASE)
        return normalized.strip()
    
    def save_thread(self, thread: EmailThread):
        """Save or update email thread."""
        thread.last_activity = datetime.now()
        
        thread_data = {
            'thread_id': thread.thread_id,
            'subject_root': thread.subject_root,
            'customer_email': thread.customer_email,
            'email_ids': thread.email_ids,
            'started_at': thread.started_at.isoformat(),
            'last_activity': thread.last_activity.isoformat(),
            'status': thread.status.value,
            'original_issue': thread.original_issue,
            'current_state': thread.current_state,
            'pending_actions': thread.pending_actions,
            'summary': thread.summary
        }
        
        try:
            existing = self.thread_collection.get(ids=[thread.thread_id])
            if existing and existing['ids']:
                self.thread_collection.update(
                    ids=[thread.thread_id],
                    documents=[json.dumps(thread_data)],
                    metadatas=[{
                        'customer_email': thread.customer_email,
                        'status': thread.status.value,
                        'subject_root': thread.subject_root
                    }]
                )
            else:
                raise Exception("Not found")
        except:
            self.thread_collection.add(
                ids=[thread.thread_id],
                documents=[json.dumps(thread_data)],
                metadatas=[{
                    'customer_email': thread.customer_email,
                    'status': thread.status.value,
                    'subject_root': thread.subject_root
                }]
            )
    
    def add_email_to_thread(
        self,
        email_id: str,
        subject: str,
        customer_email: str,
        is_reply: bool = False
    ) -> EmailThread:
        """Add email to existing thread or create new one."""
        normalized_subject = self._normalize_subject(subject)
        thread_id = f"{customer_email}:{normalized_subject}"
        
        thread = self.get_thread(thread_id)
        
        if thread is None:
            thread = EmailThread(
                thread_id=thread_id,
                subject_root=normalized_subject,
                customer_email=customer_email,
                email_ids=[email_id],
                started_at=datetime.now(),
                status=ResolutionStatus.OPEN
            )
        else:
            if email_id not in thread.email_ids:
                thread.email_ids.append(email_id)
        
        self.save_thread(thread)
        return thread
    
    # ==================== Human Feedback Methods ====================
    
    def save_feedback(self, feedback: HumanFeedback):
        """Save human feedback for learning."""
        feedback_data = {
            'feedback_id': feedback.feedback_id,
            'email_id': feedback.email_id,
            'response_id': feedback.response_id,
            'feedback_type': feedback.feedback_type,
            'original_response': feedback.original_response,
            'edited_response': feedback.edited_response,
            'feedback_notes': feedback.feedback_notes,
            'issues_identified': feedback.issues_identified,
            'tone_correction': feedback.tone_correction,
            'content_correction': feedback.content_correction,
            'policy_violation': feedback.policy_violation,
            'reviewer_id': feedback.reviewer_id,
            'reviewed_at': feedback.reviewed_at.isoformat()
        }
        
        searchable_text = f"{feedback.feedback_notes} {' '.join(feedback.issues_identified)}"
        
        self.feedback_collection.add(
            ids=[feedback.feedback_id],
            documents=[json.dumps(feedback_data)],
            metadatas=[{
                'email_id': feedback.email_id,
                'feedback_type': feedback.feedback_type,
                'has_tone_correction': feedback.tone_correction is not None,
                'has_policy_violation': feedback.policy_violation is not None
            }]
        )
    
    def get_similar_feedback(self, query: str, n_results: int = 3) -> List[HumanFeedback]:
        """Get similar past feedback for learning."""
        try:
            results = self.feedback_collection.query(
                query_texts=[query],
                n_results=n_results,
                include=["documents", "metadatas"]
            )
            
            feedbacks = []
            if results and results['documents'] and results['documents'][0]:
                for doc in results['documents'][0]:
                    data = json.loads(doc)
                    feedbacks.append(HumanFeedback(
                        feedback_id=data['feedback_id'],
                        email_id=data['email_id'],
                        response_id=data['response_id'],
                        feedback_type=data['feedback_type'],
                        original_response=data.get('original_response', ''),
                        edited_response=data.get('edited_response'),
                        feedback_notes=data.get('feedback_notes', ''),
                        issues_identified=data.get('issues_identified', []),
                        tone_correction=data.get('tone_correction'),
                        content_correction=data.get('content_correction'),
                        policy_violation=data.get('policy_violation'),
                        reviewer_id=data.get('reviewer_id'),
                        reviewed_at=datetime.fromisoformat(data.get('reviewed_at', datetime.now().isoformat()))
                    ))
            return feedbacks
        except Exception:
            return []
    
    def get_feedback_stats(self) -> Dict[str, Any]:
        """Get statistics about feedback for improvement insights."""
        try:
            all_feedback = self.feedback_collection.get(include=["metadatas"])
            
            if not all_feedback or not all_feedback['metadatas']:
                return {'total': 0, 'approved': 0, 'edited': 0, 'rejected': 0}
            
            total = len(all_feedback['metadatas'])
            approved = sum(1 for m in all_feedback['metadatas'] if m.get('feedback_type') == 'approved')
            edited = sum(1 for m in all_feedback['metadatas'] if m.get('feedback_type') == 'edited')
            rejected = sum(1 for m in all_feedback['metadatas'] if m.get('feedback_type') == 'rejected')
            tone_issues = sum(1 for m in all_feedback['metadatas'] if m.get('has_tone_correction'))
            policy_issues = sum(1 for m in all_feedback['metadatas'] if m.get('has_policy_violation'))
            
            return {
                'total': total,
                'approved': approved,
                'edited': edited,
                'rejected': rejected,
                'approval_rate': approved / total if total > 0 else 0,
                'tone_issue_rate': tone_issues / total if total > 0 else 0,
                'policy_violation_rate': policy_issues / total if total > 0 else 0
            }
        except Exception:
            return {'total': 0, 'approved': 0, 'edited': 0, 'rejected': 0}


def initialize_default_knowledge_base(kb_manager: KnowledgeBaseManager):
    """Initialize knowledge base with default FAQ entries and policy documents."""
    
    # ==================== FAQ Entries ====================
    default_entries = [
        KnowledgeBaseEntry(
            entry_id="kb_001",
            category=EmailCategory.SUPPORT,
            question="How do I reset my password?",
            answer="You can reset your password by clicking 'Forgot Password' on the login page. You'll receive a reset link via email within 5 minutes. The link is valid for 24 hours.",
            keywords=["password", "reset", "login", "forgot", "access"],
            confidence=1.0
        ),
        KnowledgeBaseEntry(
            entry_id="kb_002",
            category=EmailCategory.SUPPORT,
            question="Product not working or technical issues",
            answer="For technical issues, please try: 1) Clear your browser cache, 2) Update to the latest version, 3) Check your internet connection. If the issue persists, our technical team will investigate within 24 hours.",
            keywords=["bug", "error", "not working", "broken", "issue", "problem"],
            confidence=0.95
        ),
        KnowledgeBaseEntry(
            entry_id="kb_003",
            category=EmailCategory.SUPPORT,
            question="How to cancel subscription",
            answer="You can cancel your subscription anytime from Account Settings > Subscriptions. Your access will continue until the end of the current billing period. No refunds for partial months.",
            keywords=["cancel", "subscription", "unsubscribe", "stop", "billing"],
            confidence=1.0
        ),
        KnowledgeBaseEntry(
            entry_id="kb_004",
            category=EmailCategory.BILLING,
            question="Billing and payment issues",
            answer="We accept credit cards, debit cards, and PayPal. Charges appear as 'ACME SaaS' on statements. Billing occurs on the same date each month. For payment failures, please update your payment method in Account Settings.",
            keywords=["billing", "payment", "charge", "invoice", "credit card"],
            confidence=0.98
        ),
        KnowledgeBaseEntry(
            entry_id="kb_005",
            category=EmailCategory.BILLING,
            question="Refund eligibility",
            answer="Refunds are available within 30 days of purchase for annual plans only. Monthly subscriptions are non-refundable. Duplicate charges are refunded within 5-7 business days after verification by our billing team.",
            keywords=["refund", "money back", "return", "reimbursement", "charged twice"],
            confidence=1.0
        ),
        KnowledgeBaseEntry(
            entry_id="kb_006",
            category=EmailCategory.SALES,
            question="Pricing and plans",
            answer="We offer three plans: Starter ($19/month), Professional ($49/month), and Enterprise (custom pricing starting at $199/month). All plans include a 14-day free trial. Contact sales@acmesaas.com for Enterprise quotes.",
            keywords=["price", "cost", "plan", "tier", "pricing", "trial", "enterprise"],
            confidence=1.0
        ),
        KnowledgeBaseEntry(
            entry_id="kb_007",
            category=EmailCategory.SALES,
            question="Product features and capabilities",
            answer="Our platform includes: real-time analytics, automated workflows, team collaboration (up to 5 users on Starter, unlimited on Professional+), API access (Professional+), and priority support (Enterprise). See acmesaas.com/features for full comparison.",
            keywords=["features", "capabilities", "what can", "functionality", "includes"],
            confidence=0.95
        ),
        KnowledgeBaseEntry(
            entry_id="kb_008",
            category=EmailCategory.FEATURE_REQUEST,
            question="Feature request handling",
            answer="Thank you for your suggestion! All feature requests are logged in our product backlog. Our product team reviews requests monthly. While we cannot commit to specific timelines or guarantee implementation, popular requests are prioritized.",
            keywords=["feature", "suggestion", "enhancement", "improvement", "add", "new", "request"],
            confidence=0.9
        ),
        KnowledgeBaseEntry(
            entry_id="kb_009",
            category=EmailCategory.COMPLAINT,
            question="Service quality complaints",
            answer="We sincerely apologize for any inconvenience. All complaints are escalated to our Customer Success team who will respond within 24 hours. For urgent issues, please call our support line at 1-800-ACME-SOS.",
            keywords=["complaint", "disappointed", "unhappy", "frustrated", "angry", "poor", "terrible"],
            confidence=0.95
        ),
        KnowledgeBaseEntry(
            entry_id="kb_010",
            category=EmailCategory.GENERAL,
            question="Company contact information",
            answer="Contact us at: Email: support@acmesaas.com, Phone: 1-800-ACME-SOS (Mon-Fri 9AM-6PM EST), Live Chat: Available on our website (Mon-Fri 9AM-9PM EST), Address: 456 Innovation Drive, Austin, TX 78701",
            keywords=["contact", "phone", "email", "address", "reach", "support", "hours"],
            confidence=1.0
        ),
    ]
    
    # ==================== Policy Documents ====================
    policy_documents = [
        PolicyDocument(
            doc_id="policy_001",
            doc_type="policy",
            title="Refund Policy",
            content="""ACME SaaS Refund Policy (Effective January 2024)

1. ANNUAL SUBSCRIPTIONS
   - Full refund available within 30 days of purchase
   - After 30 days: Pro-rated refund for remaining months (minus 10% admin fee)
   - Refunds processed within 5-7 business days

2. MONTHLY SUBSCRIPTIONS
   - Non-refundable once billing cycle begins
   - Cancellation takes effect at end of current billing period
   - No partial month refunds

3. DUPLICATE CHARGES
   - Report within 60 days of charge
   - Full refund after verification (5-7 business days)
   - Verification by Billing Team required

4. SPECIAL CIRCUMSTANCES
   - Service outages >24 hours: Pro-rated credit
   - Technical issues preventing usage: Case-by-case review by Support Manager
   
IMPORTANT: Support agents CANNOT approve refunds directly. All refund requests must be escalated to the Billing Team for processing.

Contact: billing@acmesaas.com
SLA: Refund decisions within 48 hours of escalation""",
            department="billing",
            keywords=["refund", "money back", "return", "cancel", "reimbursement"],
            sla_hours=48,
            can_promise=["Escalate refund request to billing team", "Process duplicate charge refunds after verification", "Provide refund policy information"],
            cannot_promise=["Immediate refunds", "Refunds outside policy terms", "Refunds for monthly subscriptions"],
            escalation_team="Billing Team (billing@acmesaas.com)"
        ),
        PolicyDocument(
            doc_id="policy_002",
            doc_type="sla",
            title="Technical Support SLA",
            content="""ACME SaaS Technical Support Service Level Agreement

RESPONSE TIME TARGETS:
- Critical (System Down): 1 hour initial response, 4 hours resolution target
- High (Major Feature Broken): 4 hours initial response, 24 hours resolution target  
- Medium (Minor Issue): 24 hours initial response, 72 hours resolution target
- Low (Question/Guidance): 48 hours initial response

SUPPORT CHANNELS:
- Email: support@acmesaas.com (all tiers)
- Phone: 1-800-ACME-SOS (Professional and Enterprise only)
- Live Chat: Available Mon-Fri 9AM-9PM EST

ESCALATION PATH:
1. Tier 1: Initial Support Agent
2. Tier 2: Senior Technical Support (if unresolved after 24 hours)
3. Tier 3: Engineering Team (if unresolved after 72 hours)
4. Management: Support Manager (customer request or >5 day unresolved)

WHAT SUPPORT CAN DO:
- Troubleshoot technical issues
- Provide workarounds
- Escalate bugs to engineering
- Provide status updates

WHAT SUPPORT CANNOT DO:
- Guarantee specific fix timelines
- Provide refunds (Billing Team only)
- Modify customer accounts without verification
- Share other customer information""",
            department="support",
            keywords=["technical", "support", "sla", "response time", "escalation", "bug", "issue"],
            sla_hours=24,
            can_promise=["Initial response within 24 hours for standard issues", "Escalation to engineering for bugs", "Regular status updates"],
            cannot_promise=["Specific fix timelines", "Immediate resolution", "Refunds"],
            escalation_team="Senior Technical Support"
        ),
        PolicyDocument(
            doc_id="policy_003",
            doc_type="policy",
            title="Account Security and Access Policy",
            content="""ACME SaaS Account Security Policy

ACCOUNT ACCESS ISSUES:
1. Forgotten Password
   - Self-service reset via "Forgot Password" link
   - Reset email sent within 5 minutes
   - Link valid for 24 hours
   
2. Account Locked
   - Automatic lock after 5 failed attempts
   - Unlock via email verification
   - Contact support if email not received within 15 minutes

3. Suspicious Activity
   - Immediate account review by Security Team
   - User notified of all login attempts
   - Temporary access restriction may be applied
   - Security Team response within 2 hours

VERIFICATION REQUIREMENTS:
Before making account changes, support must verify:
- Registered email address
- Last 4 digits of payment method
- OR answer to security question

WHAT SUPPORT CAN DO:
- Send password reset links
- Unlock accounts after verification
- Review login history
- Enable/disable 2FA

WHAT SUPPORT CANNOT DO:
- Change email without full verification
- Share passwords
- Bypass 2FA without manager approval
- Access accounts without customer consent""",
            department="support",
            keywords=["account", "locked", "password", "access", "security", "login", "2fa", "suspicious"],
            sla_hours=2,
            can_promise=["Send password reset within 5 minutes", "Unlock account after verification", "Review suspicious activity within 2 hours"],
            cannot_promise=["Bypass security measures", "Change email without verification", "Immediate account access without verification"],
            escalation_team="Security Team (security@acmesaas.com)"
        ),
        PolicyDocument(
            doc_id="policy_004",
            doc_type="sla",
            title="Service Availability and Uptime SLA",
            content="""ACME SaaS Service Availability Agreement

UPTIME COMMITMENT:
- Target: 99.9% uptime (excludes scheduled maintenance)
- Scheduled maintenance: Sundays 2AM-6AM EST (announced 48 hours in advance)

OUTAGE COMPENSATION:
- <99.9% but >99%: 10% credit on next month
- <99% but >95%: 25% credit on next month
- <95%: 50% credit on next month

OUTAGE REPORTING:
- Check status.acmesaas.com for real-time updates
- Subscribe to status notifications
- Critical outages: Email + SMS notification to all Enterprise customers

WHAT TO TELL CUSTOMERS DURING OUTAGES:
- Acknowledge the issue
- Point to status page
- Provide estimated restoration time if available
- Do NOT promise specific compensation until verified by management

SUPPORT CANNOT:
- Guarantee specific restoration times
- Promise compensation without management approval
- Provide technical details of outages""",
            department="support",
            keywords=["outage", "down", "unavailable", "not working", "status", "uptime", "maintenance"],
            sla_hours=4,
            can_promise=["Direct to status page for updates", "Acknowledgment of issue", "Follow-up when resolved"],
            cannot_promise=["Specific restoration time", "Compensation without approval", "Technical details of outages"],
            escalation_team="Operations Team"
        ),
        PolicyDocument(
            doc_id="policy_005",
            doc_type="procedure",
            title="Enterprise Sales Inquiry Process",
            content="""ENTERPRISE SALES INQUIRY HANDLING

QUALIFICATION CRITERIA:
- 10+ users
- Custom integration needs
- Compliance requirements (SOC2, HIPAA, etc.)
- Annual contract preference

SUPPORT AGENT ACTIONS:
1. Gather basic information:
   - Company name and size
   - Number of expected users
   - Primary use case
   - Timeline for decision
   
2. Provide general information:
   - Enterprise starts at $199/month
   - Includes dedicated support
   - Custom integrations available
   - SOC2 Type II certified

3. Escalate to Sales:
   - Forward inquiry to sales@acmesaas.com
   - Sales team will respond within 1 business day
   - Include all gathered information

SUPPORT CAN:
- Share public pricing tiers
- Explain general Enterprise features
- Collect lead information
- Forward to sales team

SUPPORT CANNOT:
- Negotiate pricing
- Promise specific discounts
- Commit to custom features
- Sign contracts or agreements""",
            department="sales",
            keywords=["enterprise", "pricing", "quote", "custom", "integration", "soc2", "compliance", "users"],
            sla_hours=24,
            can_promise=["Forward inquiry to sales team", "Response from sales within 1 business day", "General feature information"],
            cannot_promise=["Specific pricing", "Discounts", "Custom development timelines"],
            escalation_team="Enterprise Sales (sales@acmesaas.com)"
        ),
        PolicyDocument(
            doc_id="policy_006",
            doc_type="procedure",
            title="Customer Complaint Handling Procedure",
            content="""CUSTOMER COMPLAINT HANDLING PROCEDURE

STEP 1: ACKNOWLEDGE
- Thank customer for feedback
- Express empathy for their frustration
- Do not be defensive

STEP 2: UNDERSTAND
- Ask clarifying questions if needed
- Document the specific complaint
- Identify root cause if possible

STEP 3: RESPOND
- Apologize for the inconvenience
- Explain what will be done
- Set realistic expectations
- Do NOT make promises outside policy

STEP 4: ESCALATE (if needed)
- Multiple unresolved issues: Senior Support
- Request for manager: Customer Success Manager
- Threat of legal action: Legal Team
- Social media threats: PR Team

STEP 5: FOLLOW UP
- Within 24 hours for high-priority
- Within 72 hours for standard
- Document resolution in CRM

COMPENSATION AUTHORITY:
- Tier 1 Support: None
- Senior Support: Up to 1 month credit
- Manager: Up to 3 months credit
- Director: Full discretion

WHAT TO AVOID:
- Promising specific outcomes
- Admitting liability
- Arguing with customer
- Sharing internal processes""",
            department="support",
            keywords=["complaint", "unhappy", "frustrated", "disappointed", "escalate", "manager", "compensation"],
            sla_hours=24,
            can_promise=["Escalation to appropriate team", "Follow-up within 24-72 hours", "Documentation of complaint"],
            cannot_promise=["Specific compensation", "Immediate resolution", "Policy exceptions"],
            escalation_team="Customer Success Manager"
        ),
        PolicyDocument(
            doc_id="policy_007",
            doc_type="policy",
            title="Data Privacy and Export Policy",
            content="""ACME SaaS DATA PRIVACY AND EXPORT POLICY

DATA EXPORT:
- All plans: Export via Settings > Data > Export
- Formats available: CSV, JSON
- Processing time: Up to 24 hours for large accounts
- Download link valid for 7 days

DATA DELETION:
- Request via support or Settings > Account > Delete
- Processing time: 30 days (per GDPR requirements)
- Irreversible after confirmation
- Backup retention: 90 days (then permanently deleted)

GDPR/CCPA COMPLIANCE:
- Data access requests: Fulfilled within 30 days
- Right to deletion: Processed within 30 days
- Data portability: Export available to all users

SUPPORT CAN:
- Explain export process
- Initiate data deletion requests
- Provide privacy policy link
- Explain retention periods

SUPPORT CANNOT:
- Access customer data without consent
- Delete data immediately (30-day process)
- Provide data to third parties
- Override retention requirements""",
            department="support",
            keywords=["data", "export", "delete", "privacy", "gdpr", "ccpa", "download", "backup"],
            sla_hours=48,
            can_promise=["Data export within 24 hours", "Deletion process initiation", "Privacy policy information"],
            cannot_promise=["Immediate data deletion", "Expedited exports", "Third-party data sharing"],
            escalation_team="Data Protection Officer (dpo@acmesaas.com)"
        ),
    ]
    
    # Clear and initialize
    kb_manager.clear()
    kb_manager.add_entries_batch(default_entries)
    
    kb_manager.clear_policies()
    kb_manager.add_policy_documents_batch(policy_documents)
    
    return len(default_entries), len(policy_documents)
