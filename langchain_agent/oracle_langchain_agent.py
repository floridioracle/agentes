"""
Oracle AI Langchain Agent
=========================

A comprehensive Langchain agent implementation based on Oracle AI Vector Search
that integrates with the existing agentic RAG system. This agent provides:

- Oracle Database 23ai Vector Store integration
- Oracle GenAI services for embeddings and LLM
- Multi-format document processing
- Chain of Thought reasoning
- Advanced retrieval and generation capabilities

Author: Agentic RAG System
"""

import os
import sys
import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import yaml
import oracledb
from datetime import datetime

# LangChain imports
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.chains import RetrievalQA
from langchain.memory import ConversationBufferWindowMemory
from langchain_community.chat_models import ChatOCIGenAI

# Oracle AI imports
try:
    from langchain_oracledb.document_loaders.oracleai import OracleDocLoader, OracleTextSplitter
    from langchain_oracledb.embeddings.oracleai import OracleEmbeddings
    from langchain_oracledb.utilities.oracleai import OracleSummary
    from langchain_oracledb.vectorstores.oraclevs import OracleVS
    from langchain_oracledb.vectorstores import oraclevs
    from langchain_community.vectorstores.utils import DistanceStrategy
    ORACLE_LANGCHAIN_AVAILABLE = True
except ImportError as e:
    print(f"Oracle LangChain not available: {e}")
    ORACLE_LANGCHAIN_AVAILABLE = False

# Local imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from OraDBVectorStore import OraDBVectorStore
from pdf_processor import DocumentProcessor
from genai_services import ORACLE_GENAI_MODELS, get_model_by_name, get_model_by_ocid, get_all_model_names
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OracleLangchainAgent:
    """
    Oracle AI Langchain Agent that combines Oracle Database 23ai Vector Search
    with LangChain's agent framework for advanced RAG capabilities.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the Oracle Langchain Agent."""
        self.config = self._load_config(config_path)
        self.connection = None
        self.vector_store = None
        self.embedder = None
        self.llm = None
        self.agent_executor = None
        self.memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            return_messages=True,
            k=10  # Keep last 10 exchanges
        )
        
        # Initialize components
        self._setup_database_connection()
        self._setup_embeddings()
        self._setup_llm()
        self._setup_vector_store()
        self._setup_agent()
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            logger.info(f"Configuration loaded from {config_path}")
            return config
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return {}
    
    def _setup_database_connection(self):
        """Establish Oracle Database connection using the same method as OraDBVectorStore."""
        try:
            username = self.config.get("ORACLE_DB_USERNAME", "ADMIN")
            password = self.config.get("ORACLE_DB_PASSWORD", "")
            dsn = self.config.get("ORACLE_DB_DSN", "")
            wallet_path = self.config.get("ORACLE_DB_WALLET_LOCATION")
            wallet_password = self.config.get("ORACLE_DB_WALLET_PASSWORD")
            
            if not password or not dsn:
                raise ValueError("Oracle DB credentials not found in config.yaml. Please set ORACLE_DB_USERNAME, ORACLE_DB_PASSWORD, and ORACLE_DB_DSN.")

            # Connect to the database using the same pattern as OraDBVectorStore
            if not wallet_path:
                logger.info(f'Connecting (no wallet) to dsn {dsn} and user {username}')
                self.connection = oracledb.connect(user=username, password=password, dsn=dsn)
            else:
                logger.info(f'Connecting (with wallet) to dsn {dsn} and user {username}')
                self.connection = oracledb.connect(
                    user=username, 
                    password=password, 
                    dsn=dsn, 
                    config_dir=wallet_path, 
                    wallet_location=wallet_path, 
                    wallet_password=wallet_password
                )
            logger.info("✅ Oracle Database connection established")
            
        except Exception as e:
            logger.error(f"❌ Failed to connect to Oracle Database: {e}")
            raise
    
    def _setup_embeddings(self):
        """Setup Oracle AI embeddings."""
        try:
            if not ORACLE_LANGCHAIN_AVAILABLE:
                logger.warning("Oracle LangChain not available, using fallback")
                return
                
            # Try Oracle GenAI first, fallback to database embeddings
            try:
                embedder_params = {
                    "provider": "ocigenai",
                    "credential_name": "OCI_CRED",
                    "compartment_id": self.config.get('OCI_COMPARTMENT_ID'),
                    "model": "cohere.embed-multilingual-v3.0"
                }
                self.embedder = OracleEmbeddings(
                    conn=self.connection, 
                    params=embedder_params
                )
                logger.info("✅ Oracle GenAI embeddings initialized")
                
            except Exception as e:
                logger.warning(f"Oracle GenAI embeddings failed, using database: {e}")
                # Fallback to database embeddings
                embedder_params = {
                    "provider": "database",
                    "model": "demo_model"  # Assumes ONNX model is loaded
                }
                self.embedder = OracleEmbeddings(
                    conn=self.connection,
                    params=embedder_params
                )
                logger.info("✅ Database embeddings initialized")
                
        except Exception as e:
            logger.error(f"❌ Failed to setup embeddings: {e}")
            logger.warning("No embedding provider available - some features may not work")
            self.embedder = None
    
    def _setup_llm(self):
        """Setup Oracle GenAI LLM."""
        try:
            # Use ChatOCIGenAI for LangChain integration
            self.llm = ChatOCIGenAI(
                model_id=self.config.get('OCI_MODEL_ID', 'cohere.command-r-plus'),
                service_endpoint=self.config.get('OCI_GENAI_ENDPOINT', 
                    'https://inference.generativeai.us-chicago-1.oci.oraclecloud.com'),
                compartment_id=self.config.get('OCI_COMPARTMENT_ID'),
                provider=self.config.get('PROVIDER', 'cohere'),
                model_kwargs={
                    "temperature": 0.3,
                    "max_tokens": 1000,
                    "top_p": 0.8,
                    "frequency_penalty": 0,
                    "presence_penalty": 0,
                },
                auth_type="API_KEY",
                auth_profile=self.config.get('OCI_CONFIG_PROFILE', 'DEFAULT')
            )
            logger.info("✅ Oracle GenAI LLM (ChatOCIGenAI) initialized")
            
        except Exception as e:
            logger.error(f"❌ Failed to setup LLM: {e}")
            logger.error("Please ensure your OCI configuration is correct in config.yaml")
            raise
    
    def _setup_vector_store(self):
        """Setup Oracle AI Vector Store."""
        try:
            if ORACLE_LANGCHAIN_AVAILABLE and self.embedder:
                # Use Oracle LangChain vector store
                self.vector_store = OracleVS(
                    client=self.connection,
                    embedding_function=self.embedder,
                    table_name="langchain_vectors",
                    distance_strategy=DistanceStrategy.DOT_PRODUCT
                )
                logger.info("✅ Oracle LangChain Vector Store initialized")
            else:
                # Fallback to custom OraDBVectorStore
                self.vector_store = OraDBVectorStore()
                logger.info("✅ Custom Oracle Vector Store initialized")
                
        except Exception as e:
            logger.error(f"❌ Failed to setup vector store: {e}")
            raise
    
    def _create_tools(self) -> List[Tool]:
        """Create tools for the agent."""
        tools = []
        
        # Document search tool
        def search_documents(query: str) -> str:
            """Search for relevant documents in the vector store."""
            try:
                if hasattr(self.vector_store, 'similarity_search'):
                    # Oracle LangChain vector store
                    docs = self.vector_store.similarity_search(query, k=5)
                    results = []
                    for doc in docs:
                        results.append(f"Content: {doc.page_content[:500]}...")
                    return "\n\n".join(results)
                else:
                    # Custom vector store
                    results = self.vector_store.query_pdf_collection(query, top_k=5)
                    return "\n\n".join([f"Content: {r['content'][:500]}..." for r in results])
            except Exception as e:
                return f"Error searching documents: {e}"
        
        tools.append(Tool(
            name="search_documents",
            description="Search for relevant documents and content in the knowledge base",
            func=search_documents
        ))
        
        # Document processing tool
        def process_document(file_path: str) -> str:
            """Process and add a document to the knowledge base."""
            try:
                processor = DocumentProcessor()
                chunks = processor.process_document(file_path)
                
                # Add to vector store
                if hasattr(self.vector_store, 'add_documents'):
                    documents = [Document(page_content=chunk['content'], 
                                        metadata=chunk.get('metadata', {})) 
                               for chunk in chunks]
                    self.vector_store.add_documents(documents)
                else:
                    # Custom vector store
                    for chunk in chunks:
                        self.vector_store.add_document(
                            chunk['content'], 
                            chunk.get('metadata', {})
                        )
                
                return f"Successfully processed and added {len(chunks)} chunks from {file_path}"
            except Exception as e:
                return f"Error processing document: {e}"
        
        tools.append(Tool(
            name="process_document",
            description="Process a document (PDF, DOCX, etc.) and add it to the knowledge base",
            func=process_document
        ))
        
        # Summary tool
        def summarize_content(content: str) -> str:
            """Generate a summary of the given content."""
            try:
                if ORACLE_LANGCHAIN_AVAILABLE:
                    summary_params = {
                        "provider": "database",
                        "glevel": "S",
                        "numParagraphs": 1,
                        "language": "english"
                    }
                    summarizer = OracleSummary(conn=self.connection, params=summary_params)
                    summary = summarizer.get_summary(content)
                    return summary[0] if summary else "No summary generated"
                else:
                    # Use LLM for summarization
                    prompt = f"Please provide a concise summary of the following content:\n\n{content[:2000]}"
                    response = self.llm.invoke([HumanMessage(content=prompt)])
                    return response.content
            except Exception as e:
                return f"Error generating summary: {e}"
        
        tools.append(Tool(
            name="summarize_content",
            description="Generate a summary of given content or documents",
            func=summarize_content
        ))
        
        return tools
    
    def _setup_agent(self):
        """Setup the LangChain agent."""
        try:
            # Create tools
            tools = self._create_tools()
            
            # Create REACT prompt template
            react_prompt_template = """You are an advanced AI assistant powered by Oracle Database 23ai and Oracle GenAI services.
You have access to a comprehensive knowledge base and can process various document formats.

Your capabilities include:
- Searching through documents using semantic similarity
- Processing and adding new documents to the knowledge base  
- Generating summaries of content
- Providing detailed, accurate answers based on retrieved information

Always use Chain of Thought reasoning:
1. Understand the user's question
2. Determine what information you need
3. Search for relevant documents
4. Analyze the retrieved information
5. Provide a comprehensive, well-structured answer

Available tools:
{tools}

Use EXACTLY this format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

            prompt = PromptTemplate.from_template(react_prompt_template)
            
            # Create REACT agent
            agent = create_react_agent(
                llm=self.llm,
                tools=tools,
                prompt=prompt
            )
            
            # Create agent executor
            self.agent_executor = AgentExecutor(
                agent=agent,
                tools=tools,
                verbose=True,
                max_iterations=5,
                stream_runnable=False,
                handle_parsing_errors=True
            )
            
            logger.info("✅ LangChain REACT agent initialized")
            
        except Exception as e:
            logger.error(f"❌ Failed to setup agent: {e}")
            raise
    
    def chat(self, message: str) -> str:
        """
        Chat with the agent.
        
        Args:
            message: User message
            
        Returns:
            Agent response
        """
        try:
            # Add message to memory
            self.memory.chat_memory.add_user_message(message)
            
            # Invoke agent with input
            response = self.agent_executor.invoke({
                "input": message
            })
            
            # Extract the output
            output = response.get("output", "No response generated")
            
            # Add response to memory
            self.memory.chat_memory.add_ai_message(output)
            
            return output
            
        except Exception as e:
            logger.error(f"Error in chat: {e}")
            error_msg = f"I encountered an error: {e}"
            self.memory.chat_memory.add_ai_message(error_msg)
            return error_msg
    
    def add_documents_from_directory(self, directory_path: str, 
                                   formats: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Process all documents in a directory and add them to the knowledge base.
        
        Args:
            directory_path: Path to directory containing documents
            formats: List of file formats to process (optional)
            
        Returns:
            Processing results
        """
        try:
            processor = DocumentProcessor(allowed_formats=formats)
            results = processor.process_directory(directory_path)
            
            total_chunks = 0
            processed_files = 0
            
            for file_path, chunks in results.items():
                if chunks:  # Only process if chunks were generated
                    # Convert to LangChain documents
                    documents = []
                    for chunk in chunks:
                        doc = Document(
                            page_content=chunk['content'],
                            metadata={
                                **chunk.get('metadata', {}),
                                'source_file': file_path,
                                'processed_at': datetime.now().isoformat()
                            }
                        )
                        documents.append(doc)
                    
                    # Add to vector store
                    if hasattr(self.vector_store, 'add_documents'):
                        self.vector_store.add_documents(documents)
                    else:
                        for doc in documents:
                            self.vector_store.add_document(
                                doc.page_content,
                                doc.metadata
                            )
                    
                    total_chunks += len(chunks)
                    processed_files += 1
                    logger.info(f"✅ Processed {file_path}: {len(chunks)} chunks")
            
            return {
                'processed_files': processed_files,
                'total_chunks': total_chunks,
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Error processing directory: {e}")
            return {
                'processed_files': 0,
                'total_chunks': 0,
                'status': 'error',
                'error': str(e)
            }
    
    def create_vector_index(self, index_name: str = "hnsw_langchain_vectors", 
                          index_type: str = "HNSW") -> bool:
        """
        Create a vector index for improved search performance.
        
        Args:
            index_name: Name of the index
            index_type: Type of index (HNSW, IVF, etc.)
            
        Returns:
            Success status
        """
        try:
            if ORACLE_LANGCHAIN_AVAILABLE and hasattr(self.vector_store, 'table_name'):
                oraclevs.create_index(
                    self.connection,
                    self.vector_store,
                    params={
                        "idx_name": index_name,
                        "idx_type": index_type
                    }
                )
                logger.info(f"✅ Vector index '{index_name}' created")
                return True
            else:
                logger.warning("Vector index creation not supported with current setup")
                return False
                
        except Exception as e:
            logger.error(f"❌ Failed to create vector index: {e}")
            return False
    
    def get_conversation_history(self) -> List[Dict[str, str]]:
        """Get the conversation history."""
        history = []
        for message in self.memory.chat_memory.messages:
            if isinstance(message, HumanMessage):
                history.append({"role": "user", "content": message.content})
            elif isinstance(message, AIMessage):
                history.append({"role": "assistant", "content": message.content})
        return history
    
    def clear_conversation_history(self):
        """Clear the conversation history."""
        self.memory.clear()
        logger.info("Conversation history cleared")
    
    def close(self):
        """Close database connections and cleanup resources."""
        try:
            if self.connection:
                self.connection.close()
                logger.info("Database connection closed")
        except Exception as e:
            logger.error(f"Error closing connection: {e}")


def main():
    """Main function for testing the agent."""
    try:
        # Initialize agent
        agent = OracleLangchainAgent()
        
        print("🤖 Oracle AI Langchain Agent initialized!")
        print("Type 'quit' to exit, 'clear' to clear history, or ask any question.")
        
        while True:
            user_input = input("\n👤 You: ").strip()
            
            if user_input.lower() == 'quit':
                break
            elif user_input.lower() == 'clear':
                agent.clear_conversation_history()
                print("🧹 Conversation history cleared!")
                continue
            elif user_input.lower().startswith('process '):
                # Process document command
                file_path = user_input[8:].strip()
                if os.path.exists(file_path):
                    print(f"📄 Processing document: {file_path}")
                    result = agent.process_document(file_path)
                    print(f"✅ {result}")
                else:
                    print(f"❌ File not found: {file_path}")
                continue
            
            if user_input:
                print("\n🤖 Agent: ", end="")
                response = agent.chat(user_input)
                print(response)
        
        # Cleanup
        agent.close()
        print("\n👋 Goodbye!")
        
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
