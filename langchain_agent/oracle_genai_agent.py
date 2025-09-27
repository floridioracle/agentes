from typing import List, Dict, Any, Optional, Union
import oci
from oci.generative_ai_inference import GenerativeAiInferenceClient
from oci.generative_ai_inference.models import GenerateTextDetails, CohereLlmInferenceRequest, OnDemandServingMode
import logging
import yaml
from pathlib import Path
from agents.agent_factory import create_agents
import os
import argparse
import logging
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from genai_services import ORACLE_GENAI_MODELS, get_model_by_name, get_model_by_ocid, get_all_model_names
from store import VectorStore
try:
    from OraDBVectorStore import OraDBVectorStore
    ORACLE_DB_AVAILABLE = True
except ImportError:
    ORACLE_DB_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class OracleGenAIAgent:
    def __init__(self, vector_store: Any, config_path: str = "config.yaml", use_cot: bool = False, collection: str = None, skip_analysis: bool = False, model_name: str = None):
        """Initialize Oracle GenAI agent with vector store and OCI Generative AI"""
        self.vector_store = vector_store
        self.use_cot = use_cot
        self.collection = collection
        self.model_name = model_name
        
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Initialize OCI Generative AI client
        self._initialize_oci_client()
        
        # Initialize specialized agents for CoT using Oracle GenAI as the LLM
        self.agents = self._create_oracle_agents() if use_cot else None
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            return config
        except FileNotFoundError:
            logger.error(f"Configuration file {config_path} not found")
            raise
        except yaml.YAMLError as e:
            logger.error(f"Error parsing configuration file: {e}")
            raise
    
    def _initialize_oci_client(self):
        """Initialize OCI Generative AI client"""
        try:
            # Get configuration from config file or environment
            compartment_id = self.config.get('OCI_COMPARTMENT_ID', os.getenv('OCI_COMPARTMENT_ID'))
            config_profile = self.config.get('OCI_CONFIG_PROFILE', 'DEFAULT')
            endpoint = self.config.get('OCI_GENAI_ENDPOINT', 'https://inference.generativeai.us-chicago-1.oci.oraclecloud.com')
            
            # Determine model to use
            model_id = self._get_model_id()
            
            if not compartment_id:
                raise ValueError("OCI_COMPARTMENT_ID must be provided in config.yaml or environment variables")
            
            # Initialize OCI config
            oci_config = oci.config.from_file('~/.oci/config', config_profile)
            
            # Create the client
            self.genai_client = oci.generative_ai_inference.GenerativeAiInferenceClient(
                config=oci_config, 
                service_endpoint=endpoint, 
                retry_strategy=oci.retry.NoneRetryStrategy(), 
                timeout=(10, 240)
            )
            
            self.compartment_id = compartment_id
            self.model_id = model_id
            
            # Log which model is being used
            model_info = get_model_by_ocid(model_id)
            model_display_name = model_info['name'] if model_info else model_id
            logger.info(f"Successfully initialized Oracle GenAI client with model: {model_display_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize OCI Generative AI client: {e}")
            raise
    
    def _get_model_id(self) -> str:
        """Get the model ID to use based on priority: parameter > config > default"""
        # Priority 1: Model name provided as parameter
        if self.model_name:
            model_info = get_model_by_name(self.model_name)
            if model_info:
                logger.info(f"Using model from parameter: {self.model_name}")
                return model_info['ocid']
            else:
                # Check if it's already an OCID
                if self.model_name.startswith('ocid1.generativeaimodel'):
                    logger.info(f"Using OCID from parameter: {self.model_name}")
                    return self.model_name
                else:
                    logger.warning(f"Model '{self.model_name}' not found in registry, falling back to config/default")
        
        # Priority 2: Model from config file
        config_model = self.config.get('OCI_MODEL_ID')
        if config_model:
            # Check if it's a model name or OCID
            model_info = get_model_by_name(config_model)
            if model_info:
                logger.info(f"Using model from config: {config_model}")
                return model_info['ocid']
            elif config_model.startswith('ocid1.generativeaimodel'):
                logger.info(f"Using OCID from config: {config_model}")
                return config_model
        
        # Priority 3: Default model (XAI Grok-3)
        default_model = ORACLE_GENAI_MODELS['xai']['grok-3']['ocid']
        logger.info(f"Using default model: {ORACLE_GENAI_MODELS['xai']['grok-3']['name']}")
        return default_model
    
    def get_available_models(self) -> Dict[str, List[str]]:
        """Get list of all available models organized by vendor"""
        models_by_vendor = {}
        for vendor, models in ORACLE_GENAI_MODELS.items():
            models_by_vendor[vendor] = [model_info['name'] for model_info in models.values()]
        return models_by_vendor
    
    def get_current_model_info(self) -> Dict[str, Any]:
        """Get information about the currently selected model"""
        return get_model_by_ocid(self.model_id)
    
    def set_model(self, model_name: str) -> bool:
        """Change the current model and reinitialize the client"""
        try:
            # Validate the model exists
            model_info = get_model_by_name(model_name)
            if not model_info:
                # Check if it's an OCID
                if model_name.startswith('ocid1.generativeaimodel'):
                    model_info = get_model_by_ocid(model_name)
                    if not model_info:
                        logger.error(f"Model OCID '{model_name}' not found in registry")
                        return False
                else:
                    logger.error(f"Model '{model_name}' not found in registry")
                    return False
            
            # Update model name and reinitialize
            self.model_name = model_info['name']
            self._initialize_oci_client()
            
            logger.info(f"Successfully switched to model: {model_info['name']}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to switch model: {e}")
            return False
    
    def _create_oracle_agents(self):
        """Create specialized agents using Oracle GenAI as the LLM"""
        # Create a mock LLM wrapper for Oracle GenAI to work with agent factory
        class OracleGenAILLM:
            def __init__(self, oracle_agent):
                self.oracle_agent = oracle_agent
            
            def invoke(self, messages):
                # Extract the user message content
                if isinstance(messages, list):
                    # Handle different message formats
                    if messages:
                        last_message = messages[-1]
                        if hasattr(last_message, 'content'):
                            user_content = last_message.content
                        elif isinstance(last_message, dict):
                            user_content = last_message.get("content", "")
                        else:
                            user_content = str(last_message)
                    else:
                        user_content = ""
                else:
                    # Handle single message
                    if hasattr(messages, 'content'):
                        user_content = messages.content
                    else:
                        user_content = str(messages)
                
                # Generate response using Oracle GenAI
                response_text = self.oracle_agent._generate_oci_response(user_content)
                
                # Return in expected format
                class MockResponse:
                    def __init__(self, content):
                        self.content = content
                
                return MockResponse(response_text)
        
        # Create the mock LLM
        oracle_llm = OracleGenAILLM(self)
        
        # Use the agent factory to create specialized agents
        try:
            return create_agents(oracle_llm, self.vector_store)
        except Exception as e:
            logger.warning(f"Could not create specialized agents: {e}")
            return None
    
    def _generate_oci_response(self, prompt: str, max_tokens: int = 1000, temperature: float = 0.1) -> str:
        """Generate response using OCI Generative AI"""
        try:
            # Create content
            content = oci.generative_ai_inference.models.TextContent()
            content.text = prompt
            
            # Create message
            message = oci.generative_ai_inference.models.Message()
            message.role = "USER"
            message.content = [content]
            
            # Create chat request
            chat_request = oci.generative_ai_inference.models.GenericChatRequest()
            chat_request.api_format = oci.generative_ai_inference.models.BaseChatRequest.API_FORMAT_GENERIC
            chat_request.messages = [message]
            chat_request.max_tokens = max_tokens
            chat_request.temperature = temperature
            
            # Get current model info to determine supported parameters
            current_model = get_model_by_ocid(self.model_id)
            model_vendor = current_model.get('vendor', 'unknown') if current_model else 'unknown'
            
            # Set parameters based on model vendor compatibility
            if model_vendor == 'xai':
                # XAI models (Grok) don't support presence_penalty and frequency_penalty
                chat_request.top_p = 1
                chat_request.top_k = 0
            elif model_vendor == 'cohere':
                # Cohere models support most parameters
                chat_request.frequency_penalty = 0
                chat_request.presence_penalty = 0
                chat_request.top_p = 1
                chat_request.top_k = 0
            elif model_vendor == 'meta':
                # Meta models (Llama) support most parameters
                chat_request.frequency_penalty = 0
                chat_request.presence_penalty = 0
                chat_request.top_p = 1
                chat_request.top_k = 0
            else:
                # Default safe parameters for unknown models
                chat_request.top_p = 1
            
            # Create chat detail
            chat_detail = oci.generative_ai_inference.models.ChatDetails()
            chat_detail.serving_mode = oci.generative_ai_inference.models.OnDemandServingMode(model_id=self.model_id)
            chat_detail.chat_request = chat_request
            chat_detail.compartment_id = self.compartment_id
            
            # Get response
            chat_response = self.genai_client.chat(chat_detail)
            
            # Extract the response text
            if hasattr(chat_response.data, 'chat_response') and hasattr(chat_response.data.chat_response, 'choices'):
                if chat_response.data.chat_response.choices:
                    choice = chat_response.data.chat_response.choices[0]
                    if hasattr(choice, 'message') and hasattr(choice.message, 'content'):
                        if choice.message.content:
                            return choice.message.content[0].text
            
            logger.error("Unexpected response structure from Oracle GenAI")
            return "Error: Could not parse response from Oracle GenAI"
            
        except Exception as e:
            logger.error(f"Error generating response from Oracle GenAI: {e}")
            return f"Error: {str(e)}"
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """Process a user query using the agentic RAG pipeline"""
        # Auto-determine collection if not specified
        if not self.collection:
            self.collection = self._determine_collection(query)
        
        logger.info(f"Processing query with collection: {self.collection}")
        
        # Process based on collection type and CoT setting
        if self.collection == "General Knowledge":
            # For General Knowledge, directly use general response
            if self.use_cot:
                return self._process_query_with_cot(query)
            else:
                return self._generate_general_response(query)
        else:
            # For PDF or Repository collections, use context-based processing
            if self.use_cot:
                return self._process_query_with_cot(query)
            else:
                return self._process_query_standard(query)
    
    def _parse_plan_steps(self, plan: str) -> List[str]:
        """Parse a plan into discrete steps, handling numbered lists and bullet points"""
        import re
        
        lines = plan.strip().split('\n')
        steps = []
        current_step = ""
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Check if this line starts a new step (numbered or bullet point)
            if re.match(r'^(\d+\.|\d+\)|-|\*|\•)', line):
                # If we have a current step, save it
                if current_step:
                    steps.append(current_step.strip())
                # Start new step
                current_step = line
            else:
                # This is a continuation of the current step
                if current_step:
                    current_step += " " + line
                else:
                    # If no current step and this doesn't look like a step marker, treat as a step
                    current_step = line
        
        # Don't forget the last step
        if current_step:
            steps.append(current_step.strip())
        
        # If no structured steps found, fall back to splitting by sentences or paragraphs
        if not steps:
            # Try splitting by double newlines first (paragraphs)
            paragraphs = plan.split('\n\n')
            if len(paragraphs) > 1:
                steps = [p.strip() for p in paragraphs if p.strip()]
            else:
                # Fall back to splitting by periods for sentences
                sentences = plan.split('.')
                steps = [s.strip() + '.' for s in sentences if s.strip()]
        
        return steps[:4]  # Limit to maximum 4 steps as intended
    
    def _determine_collection(self, query: str) -> str:
        """Determine which collection to query based on the query content"""
        # Check if we have any PDF documents by checking collection count
        try:
            # Handle both Oracle DB and ChromaDB vector stores
            if hasattr(self.vector_store, 'get_collection_count'):
                # Oracle DB vector store
                pdf_count = self.vector_store.get_collection_count("pdf_documents")
            else:
                # ChromaDB vector store
                pdf_count = self.vector_store.pdf_collection.count()
            
            if pdf_count > 0:
                logger.info(f"Found {pdf_count} PDF documents, using PDF Collection")
                return "PDF Collection"
        except Exception as e:
            logger.debug(f"Error checking PDF collection: {e}")
        
        # Check if we have any repository content
        try:
            if hasattr(self.vector_store, 'get_collection_count'):
                # Oracle DB vector store
                repo_count = self.vector_store.get_collection_count("repository_documents")
            else:
                # ChromaDB vector store
                repo_count = self.vector_store.repo_collection.count()
            
            if repo_count > 0:
                logger.info(f"Found {repo_count} repository documents, using Repository Collection")
                return "Repository Collection"
        except Exception as e:
            logger.debug(f"Error checking repository collection: {e}")
        
        # Check if we have any web content
        try:
            if hasattr(self.vector_store, 'get_collection_count'):
                # Oracle DB vector store
                web_count = self.vector_store.get_collection_count("web_documents")
            else:
                # ChromaDB vector store
                web_count = self.vector_store.web_collection.count()
            
            if web_count > 0:
                logger.info(f"Found {web_count} web documents, using Web Knowledge Base")
                return "Web Knowledge Base"
        except Exception as e:
            logger.debug(f"Error checking web collection: {e}")
        
        # Default to general knowledge if no context found
        logger.info("No specific context found, using General Knowledge")
        return "General Knowledge"
    
    def _process_query_with_cot(self, query: str) -> Dict[str, Any]:
        """Process query using Chain of Thought reasoning with multiple agents"""
        logger.info("Processing query with Chain of Thought reasoning using Oracle GenAI")
        
        # Get initial context based on selected collection
        initial_context = []
        if self.collection == "PDF Collection":
            logger.info(f"Retrieving context from PDF Collection for query: '{query}'")
            pdf_context = self.vector_store.query_pdf_collection(query)
            initial_context.extend(pdf_context)
            logger.info(f"Retrieved {len(pdf_context)} chunks from PDF Collection")
            # Log each chunk with citation number but not full content
            for i, chunk in enumerate(pdf_context):
                source = chunk["metadata"].get("source", "Unknown")
                pages = chunk["metadata"].get("page_numbers", [])
                logger.info(f"Source [{i+1}]: {source} (pages: {pages})")
                # Only log content preview at debug level
                content_preview = chunk["content"][:150] + "..." if len(chunk["content"]) > 150 else chunk["content"]
                logger.debug(f"Content preview for source [{i+1}]: {content_preview}")
        elif self.collection == "Repository Collection":
            logger.info(f"Retrieving context from Repository Collection for query: '{query}'")
            repo_context = self.vector_store.query_repo_collection(query)
            initial_context.extend(repo_context)
            logger.info(f"Retrieved {len(repo_context)} chunks from Repository Collection")
            # Log each chunk with citation number but not full content
            for i, chunk in enumerate(repo_context):
                source = chunk["metadata"].get("source", "Unknown")
                file_path = chunk["metadata"].get("file_path", "Unknown")
                logger.info(f"Source [{i+1}]: {source} (file: {file_path})")
                # Only log content preview at debug level
                content_preview = chunk["content"][:150] + "..." if len(chunk["content"]) > 150 else chunk["content"]
                logger.debug(f"Content preview for source [{i+1}]: {content_preview}")
        elif self.collection == "Web Knowledge Base":
            logger.info(f"Retrieving context from Web Knowledge Base for query: '{query}'")
            web_context = self.vector_store.query_web_collection(query)
            initial_context.extend(web_context)
            logger.info(f"Retrieved {len(web_context)} chunks from Web Knowledge Base")
            # Log each chunk with citation number but not full content
            for i, chunk in enumerate(web_context):
                source = chunk["metadata"].get("source", "Unknown")
                title = chunk["metadata"].get("title", "Unknown")
                logger.info(f"Source [{i+1}]: {source} (title: {title})")
                # Only log content preview at debug level
                content_preview = chunk["content"][:150] + "..." if len(chunk["content"]) > 150 else chunk["content"]
                logger.debug(f"Content preview for source [{i+1}]: {content_preview}")
        # For General Knowledge, no context is needed
        else:
            logger.info("Using General Knowledge collection, no context retrieval needed")
        
        try:
            # Step 1: Planning
            logger.info("Step 1: Planning")
            if not self.agents or "planner" not in self.agents:
                logger.warning("No planner agent available, using direct response")
                return self._generate_general_response(query)
            
            try:
                plan = self.agents["planner"].plan(query, initial_context)
                logger.info(f"Generated plan:\n{plan}")
            except Exception as e:
                logger.error(f"Error in planning step: {str(e)}")
                logger.info("Falling back to general response")
                return self._generate_general_response(query)
            
            # Step 2: Research each step (if researcher is available)
            logger.info("Step 2: Research")
            research_results = []
            
            # Parse steps more intelligently - look for numbered steps or bullet points
            steps = self._parse_plan_steps(plan)
            logger.info(f"Parsed {len(steps)} main steps from plan")
            
            if self.agents.get("researcher") is not None and initial_context:
                for step in steps:
                    try:
                        step_research = self.agents["researcher"].research(query, step)
                        # Extract findings from research result
                        findings = step_research.get("findings", []) if isinstance(step_research, dict) else []
                        research_results.append({"step": step, "findings": findings})
                        
                        # Log which sources were used for this step
                        try:
                            source_indices = [initial_context.index(finding) + 1 for finding in findings if finding in initial_context]
                            logger.info(f"Research for step: {step}\nUsing sources: {source_indices}")
                        except ValueError as ve:
                            logger.warning(f"Could not find some findings in initial context: {str(ve)}")
                    except Exception as e:
                        logger.error(f"Error during research for step '{step}': {str(e)}")
                        research_results.append({"step": step, "findings": []})
            else:
                # If no researcher or no context, use the steps directly
                research_results = [{"step": step, "findings": []} for step in steps]
                logger.info("No research performed (no researcher agent or no context available)")
            
            # Step 3: Reasoning about each step
            logger.info("Step 3: Reasoning")
            if not self.agents.get("reasoner"):
                logger.warning("No reasoner agent available, using direct response")
                return self._generate_general_response(query)
            
            reasoning_steps = []
            for result in research_results:
                try:
                    step_reasoning = self.agents["reasoner"].reason(
                        query,
                        result["step"],
                        result["findings"] if result["findings"] else [{"content": "Using general knowledge", "metadata": {"source": "General Knowledge"}}]
                    )
                    reasoning_steps.append(step_reasoning)
                    logger.info(f"Reasoning for step: {result['step']}\n{step_reasoning}")
                except Exception as e:
                    logger.error(f"Error in reasoning for step '{result['step']}': {str(e)}")
                    reasoning_steps.append(f"Error in reasoning for this step: {str(e)}")
            
            # Step 4: Synthesize final answer
            logger.info("Step 4: Synthesis")
            if not self.agents.get("synthesizer"):
                logger.warning("No synthesizer agent available, using direct response")
                return self._generate_general_response(query)
            
            try:
                final_answer = self.agents["synthesizer"].synthesize(query, reasoning_steps)
                logger.info(f"Final synthesized answer:\n{final_answer}")
            except Exception as e:
                logger.error(f"Error in synthesis step: {str(e)}")
                logger.info("Falling back to general response")
                return self._generate_general_response(query)
            
            return {
                "answer": final_answer,
                "context": initial_context,
                "reasoning_steps": reasoning_steps
            }
        except Exception as e:
            logger.error(f"Error in CoT processing: {str(e)}", exc_info=True)
            logger.info("Falling back to general response")
            return self._generate_general_response(query)
    
    def _process_query_standard(self, query: str) -> Dict[str, Any]:
        """Process query using standard approach without Chain of Thought"""
        # Initialize context variables
        context = []
        
        # Get context based on selected collection
        if self.collection == "PDF Collection":
            logger.info(f"Retrieving context from PDF Collection for query: '{query}'")
            context = self.vector_store.query_pdf_collection(query)
            logger.info(f"Retrieved {len(context)} chunks from PDF Collection")
        elif self.collection == "Repository Collection":
            logger.info(f"Retrieving context from Repository Collection for query: '{query}'")
            context = self.vector_store.query_repo_collection(query)
            logger.info(f"Retrieved {len(context)} chunks from Repository Collection")
        elif self.collection == "Web Knowledge Base":
            logger.info(f"Retrieving context from Web Knowledge Base for query: '{query}'")
            context = self.vector_store.query_web_collection(query)
            logger.info(f"Retrieved {len(context)} chunks from Web Knowledge Base")
        
        # Generate response using context if available, otherwise use general knowledge
        if context:
            logger.info(f"Generating response using {len(context)} context chunks")
            response = self._generate_response(query, context)
        else:
            logger.info("No context found, using general knowledge")
            response = self._generate_general_response(query)
        
        return response
    
    def _generate_response(self, query: str, context: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate a response based on the query and context using Oracle GenAI"""
        # Format context for the prompt
        formatted_context = "\n\n".join([f"Context {i+1}:\n{item['content']}" 
                                       for i, item in enumerate(context)])
        
        # Create the prompt
        prompt = f"""You are an AI assistant answering questions based on the provided context.
Answer the question based on the context provided. If the answer is not in the context, say "I don't have enough information to answer this question." Be concise and accurate.

Context:
{formatted_context}

Question: {query}

Answer:"""
        
        # Generate response using Oracle GenAI
        response_text = self._generate_oci_response(prompt)
        
        # Add sources to response if available
        sources = {}
        if context:
            # Group sources by document
            for item in context:
                source = item['metadata'].get('source', 'Unknown')
                if source not in sources:
                    sources[source] = set()
                
                # Add page number if available
                if 'page' in item['metadata']:
                    sources[source].add(str(item['metadata']['page']))
                # Add file path if available for code
                if 'file_path' in item['metadata']:
                    sources[source] = item['metadata']['file_path']
            
            # Print concise source information
            print("\nSources detected:")
            for source, details in sources.items():
                if isinstance(details, set):  # PDF with pages
                    pages = ", ".join(sorted(details))
                    print(f"Document: {source} (pages: {pages})")
                else:  # Code with file path
                    print(f"Code file: {source}")
        
        return {
            "answer": response_text,
            "context": context,
            "sources": sources if context else {}
        }

    def _generate_general_response(self, query: str) -> Dict[str, Any]:
        """Generate a response using general knowledge when no context is available"""
        prompt = f"""You are a helpful AI assistant. Answer the following query using your general knowledge.

Query: {query}

Answer:"""
        
        response_text = self._generate_oci_response(prompt)
        
        return {
            "answer": response_text,
            "context": []
        }

def main():
    parser = argparse.ArgumentParser(description="Query documents using Oracle GenAI")
    parser.add_argument("--query", required=True, help="Query to process")
    parser.add_argument("--store-path", default="chroma_db", help="Path to the vector store")
    parser.add_argument("--config", default="config.yaml", help="Path to configuration file")
    parser.add_argument("--use-cot", action="store_true", help="Enable Chain of Thought reasoning")
    parser.add_argument("--collection", choices=["PDF Collection", "Repository Collection", "Web Knowledge Base", "General Knowledge"], 
                        help="Specify which collection to query")
    parser.add_argument("--skip-analysis", action="store_true", help="Skip query analysis step")
    parser.add_argument("--verbose", action="store_true", help="Show full content of sources")
    parser.add_argument("--model", help="Specify the Oracle GenAI model to use (e.g., 'xai.grok-3', 'meta.llama-3.3-70b-instruct')")
    parser.add_argument("--list-models", action="store_true", help="List all available Oracle GenAI models")
    
    args = parser.parse_args()
    
    # Handle list models command
    if args.list_models:
        print("\nAvailable Oracle GenAI Models:")
        print("=" * 50)
        
        for vendor, models in ORACLE_GENAI_MODELS.items():
            print(f"\n{vendor.upper()} Models:")
            for model_key, model_info in models.items():
                print(f"  - {model_info['name']} (v{model_info['version']})")
                print(f"    Description: {model_info['description'][:80]}...")
        
        print("\nUsage: --model <model_name>")
        print("Example: --model xai.grok-3")
        return
    
    print("\nInitializing Oracle GenAI RAG agent...")
    print("=" * 50)
    
    try:
        # Initialize vector store (prefer Oracle DB if available)
        if ORACLE_DB_AVAILABLE:
            try:
                store = OraDBVectorStore()
                print("✅ Using Oracle Database 23ai for vector storage")
            except Exception as e:
                print(f"⚠️ Error initializing Oracle DB: {str(e)}")
                print("Falling back to ChromaDB")
                store = VectorStore(persist_directory=args.store_path)
        else:
            store = VectorStore(persist_directory=args.store_path)
            print("⚠️ Oracle DB not available, using ChromaDB for vector storage")
        
        agent = OracleGenAIAgent(
            store, 
            config_path=args.config,
            use_cot=args.use_cot, 
            collection=args.collection,
            skip_analysis=args.skip_analysis,
            model_name=args.model
        )
        
        # Display current model info
        current_model = agent.get_current_model_info()
        if current_model:
            print(f"Using model: {current_model['name']} (v{current_model['version']})")
            print(f"Vendor: {current_model['vendor'].upper()}")
        else:
            print(f"Using model: {agent.model_id}")
        
        print(f"\nProcessing query: {args.query}")
        print("=" * 50)
        
        response = agent.process_query(args.query)
        
        print("\nResponse:")
        print("-" * 50)
        print(response["answer"])
        
        if response.get("reasoning_steps"):
            print("\nReasoning Steps:")
            print("-" * 50)
            for i, step in enumerate(response["reasoning_steps"]):
                print(f"\nStep {i+1}:")
                print(step)
        
        if response.get("context"):
            print("\nSources used:")
            print("-" * 50)
            
            # Print concise list of sources
            for i, ctx in enumerate(response["context"]):
                source = ctx["metadata"].get("source", "Unknown")
                if "page_numbers" in ctx["metadata"]:
                    pages = ctx["metadata"].get("page_numbers", [])
                    print(f"[{i+1}] {source} (pages: {pages})")
                else:
                    file_path = ctx["metadata"].get("file_path", "Unknown")
                    print(f"[{i+1}] {source} (file: {file_path})")
                
                # Only print content if verbose flag is set
                if args.verbose:
                    content_preview = ctx["content"][:300] + "..." if len(ctx["content"]) > 300 else ctx["content"]
                    print(f"    Content: {content_preview}\n")
    
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        exit(1)

if __name__ == "__main__":
    main()
