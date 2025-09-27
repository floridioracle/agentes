import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gradio as gr
from typing import List, Dict, Any
from pathlib import Path
import tempfile
from dotenv import load_dotenv
import yaml
import torch
import time
import gc
import warnings
from sentence_transformers import SentenceTransformer
from store import VectorStore
try:
    from OraDBVectorStore import OraDBVectorStore
    ORACLE_DB_AVAILABLE = True
except ImportError:
    ORACLE_DB_AVAILABLE = False
from pdf_processor import DocumentProcessor
from web_processor import WebProcessor
from repo_processor import RepoProcessor
try:
    from langchain_agent.oracle_genai_agent import OracleGenAIAgent
    from genai_services import ORACLE_GENAI_MODELS, get_all_model_names
    ORACLE_GENAI_AVAILABLE = True
except ImportError:
    ORACLE_GENAI_AVAILABLE = False

from local_rag_agent import LocalRAGAgent
from rag_agent import RAGAgent

# Load environment variables and config (suppress warnings for missing .env file)
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    load_dotenv()

def load_config():
    """Load configuration from config.yaml"""
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        return config.get('HUGGING_FACE_HUB_TOKEN')
    except Exception as e:
        print(f"Error loading config: {str(e)}")
        return None

# Initialize components
document_processor = DocumentProcessor()
web_processor = WebProcessor()
repo_processor = RepoProcessor()

# Initialize vector store (prefer Oracle DB if available)
if ORACLE_DB_AVAILABLE:
    try:
        vector_store = OraDBVectorStore()
        print("Using Oracle DB 23ai for vector storage")
    except Exception as e:
        print(f"Error initializing Oracle DB: {str(e)}")
        print("Falling back to ChromaDB")
        vector_store = VectorStore()
else:
    vector_store = VectorStore()
    print("Using ChromaDB for vector storage (Oracle DB not available)")

# Initialize agents
hf_token = load_config()
openai_key = os.getenv("OPENAI_API_KEY")

# Initialize agents with use_cot=True to ensure CoT is available
# Default to Ollama qwen2, fall back to Mistral if available
# try:
#     local_agent = LocalRAGAgent(vector_store, model_name="ollama:qwen2", use_cot=True)
#     print("Using Ollama qwen2 as default model")
# except Exception as e:
#     print(f"Could not initialize Ollama qwen2: {str(e)}")
#     local_agent = LocalRAGAgent(vector_store, use_cot=True) if hf_token else None
#     print("Falling back to Local Mistral model" if hf_token else "No local model available")
    
# openai_agent = RAGAgent(vector_store, openai_api_key=openai_key, use_cot=True) if openai_key else None

# Initialize Oracle GenAI agent if available
try:
    oracle_genai_agent = OracleGenAIAgent(vector_store, use_cot=True) if ORACLE_GENAI_AVAILABLE else None
    if oracle_genai_agent:
        print("Using Oracle GenAI as default model")
    else:
        print("Oracle GenAI not available")
except Exception as e:
    print(f"Could not initialize Oracle GenAI agent: {str(e)}")
    oracle_genai_agent = None

# Initialize other agents as fallbacks (only if needed)
local_agent = None  # Disabled - not needed
openai_agent = RAGAgent(vector_store, openai_api_key=openai_key, use_cot=True) if openai_key else None
if openai_agent:
    print("OpenAI model available as fallback")

def process_document_file(file: tempfile._TemporaryFileWrapper) -> str:
    """Process uploaded document file (PDF, DOCX, PPTX, HTML, images, etc.)"""
    try:
        chunks, document_id = document_processor.process_document(file.name)
        vector_store.add_pdf_chunks(chunks, document_id=document_id)
        file_type = Path(file.name).suffix.upper()
        return f"✓ Successfully processed {file_type} document and added {len(chunks)} chunks to knowledge base (ID: {document_id})"
    except Exception as e:
        return f"✗ Error processing document: {str(e)}"

def process_url(url: str) -> str:
    """Process web content from URL"""
    try:
        # Process URL and get chunks
        chunks = web_processor.process_url(url)
        if not chunks:
            return "✗ No content extracted from URL"
            
        # Add chunks to vector store with URL as source ID
        vector_store.add_web_chunks(chunks, source_id=url)
        return f"✓ Successfully processed URL and added {len(chunks)} chunks to knowledge base"
    except Exception as e:
        return f"✗ Error processing URL: {str(e)}"

def process_repo(repo_path: str) -> str:
    """Process repository content"""
    try:
        # Process repository and get chunks
        chunks, document_id = repo_processor.process_repo(repo_path)
        if not chunks:
            return "✗ No content extracted from repository"
            
        # Add chunks to vector store
        vector_store.add_repo_chunks(chunks, document_id=document_id)
        return f"✓ Successfully processed repository and added {len(chunks)} chunks to knowledge base (ID: {document_id})"
    except Exception as e:
        return f"✗ Error processing repository: {str(e)}"

def chat(message: str, history: List[dict], agent_type: str, use_cot: bool, collection: str, oracle_model: str = None) -> List[dict]:
    """Process chat message using selected agent and collection"""
    try:
        print("\n" + "="*50)
        print(f"New message received: {message}")
        print(f"Agent: {agent_type}, CoT: {use_cot}, Collection: {collection}")
        print("="*50 + "\n")
        
        # Determine if we should skip analysis based on collection and interface type
        # Skip analysis for General Knowledge or when using standard chat interface (not CoT)
        skip_analysis = collection == "General Knowledge" or not use_cot
        
        # Map collection names to agent collection names
        collection_mapping = {
            "Document Collection": "PDF Collection",
            "Repository Collection": "Repository Collection",
            "Web Knowledge Base": "Web Knowledge Base",
            "General Knowledge": "General Knowledge"
        }
        
        # Get the actual collection name
        actual_collection = collection_mapping.get(collection, "pdf_documents")
        
        # Parse agent type to determine model and quantization
        quantization = None
        model_name = None
        
        if "4-bit" in agent_type:
            quantization = "4bit"
            model_type = "Local (Mistral)"
        elif "8-bit" in agent_type:
            quantization = "8bit"
            model_type = "Local (Mistral)"
        elif agent_type == "openai":
            model_type = "OpenAI"
        elif agent_type == "oracle-genai":
            model_type = "Oracle GenAI"
        else:
            # All other models are treated as Ollama models
            model_type = "Ollama"
            model_name = agent_type
        
        # Select appropriate agent and reinitialize with correct settings
        if model_type == "OpenAI":
            if not openai_key:
                response_text = "OpenAI key not found. Please check your config."
                print(f"Error: {response_text}")
                history.append({"role": "user", "content": message})
                history.append({"role": "assistant", "content": response_text})
                return history
            agent = RAGAgent(vector_store, openai_api_key=openai_key, use_cot=use_cot, 
                            collection=actual_collection, skip_analysis=skip_analysis)
        elif model_type == "Local (Mistral)":
            # For HF models, we need the token
            if not hf_token:
                response_text = "Local agent not available. Please check your HuggingFace token configuration."
                print(f"Error: {response_text}")
                history.append({"role": "user", "content": message})
                history.append({"role": "assistant", "content": response_text})
                return history
            agent = LocalRAGAgent(vector_store, use_cot=use_cot, collection=actual_collection, 
                                 skip_analysis=skip_analysis, quantization=quantization)
        elif model_type == "Oracle GenAI":
            if not oracle_genai_agent:
                response_text = "Oracle GenAI agent not available. Please check your Oracle Cloud configuration."
                print(f"Error: {response_text}")
                history.append({"role": "user", "content": message})
                history.append({"role": "assistant", "content": response_text})
                return history
            # Use selected Oracle GenAI model if provided
            selected_model = oracle_model if oracle_model and oracle_model != "Default" else None
            agent = OracleGenAIAgent(vector_store, use_cot=use_cot, collection=actual_collection, skip_analysis=skip_analysis, model_name=selected_model)
        else:  # Ollama models
            try:
                agent = LocalRAGAgent(vector_store, model_name=model_name, use_cot=use_cot, 
                                     collection=actual_collection, skip_analysis=skip_analysis)
            except Exception as e:
                response_text = f"Error initializing Ollama model: {str(e)}"
                print(f"Error: {response_text}")
                history.append({"role": "user", "content": message})
                history.append({"role": "assistant", "content": response_text})
                return history
        
        # Process query and get response
        print("Processing query...")
        response = agent.process_query(message)
        print("Query processed successfully")
        
        # Handle string responses from Ollama models
        if isinstance(response, str):
            response = {
                "answer": response,
                "reasoning_steps": [response] if use_cot else [],
                "context": []
            }
        
        # Format response with reasoning steps if CoT is enabled
        if use_cot and isinstance(response, dict) and "reasoning_steps" in response:
            formatted_response = "🤔 Let me think about this step by step:\n\n"
            print("\nChain of Thought Reasoning Steps:")
            print("-" * 50)
            
            # Add each reasoning step with conclusion
            for i, step in enumerate(response["reasoning_steps"], 1):
                step_text = f"Step {i}:\n{step}\n"
                formatted_response += step_text
                print(step_text)
                
                # Add intermediate response to chat history to show progress
                history.append({"role": "assistant", "content": f"🔄 Step {i} Conclusion:\n{step}"})
            
            # Add final answer
            print("\nFinal Answer:")
            print("-" * 50)
            final_answer = "\n🎯 Final Answer:\n" + response.get("answer", "No answer provided")
            formatted_response += final_answer
            print(final_answer)
            
            # Add sources if available
            if response.get("context"):
                print("\nSources Used:")
                print("-" * 50)
                sources_text = "\n📚 Sources used:\n"
                formatted_response += sources_text
                print(sources_text)
                
                for ctx in response["context"]:
                    if isinstance(ctx, dict) and "metadata" in ctx:
                        source = ctx["metadata"].get("source", "Unknown")
                        if "page_numbers" in ctx["metadata"]:
                            pages = ctx["metadata"].get("page_numbers", [])
                            source_line = f"- {source} (pages: {pages})\n"
                        else:
                            file_path = ctx["metadata"].get("file_path", "Unknown")
                            source_line = f"- {source} (file: {file_path})\n"
                        formatted_response += source_line
                        print(source_line)
            
            # Add final formatted response to history
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": formatted_response})
        else:
            # For standard response (no CoT)
            formatted_response = response.get("answer", "No answer provided") if isinstance(response, dict) else str(response)
            print("\nStandard Response:")
            print("-" * 50)
            print(formatted_response)
            
            # Add sources if available
            if isinstance(response, dict) and response.get("context"):
                print("\nSources Used:")
                print("-" * 50)
                sources_text = "\n\n📚 Sources used:\n"
                formatted_response += sources_text
                print(sources_text)
                
                for ctx in response["context"]:
                    if isinstance(ctx, dict) and "metadata" in ctx:
                        source = ctx["metadata"].get("source", "Unknown")
                        if "page_numbers" in ctx["metadata"]:
                            pages = ctx["metadata"].get("page_numbers", [])
                            source_line = f"- {source} (pages: {pages})\n"
                        else:
                            file_path = ctx["metadata"].get("file_path", "Unknown")
                            source_line = f"- {source} (file: {file_path})\n"
                        formatted_response += source_line
                        print(source_line)
            
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": formatted_response})
        
        print("\n" + "="*50)
        print("Response complete")
        print("="*50 + "\n")
        
        return history
    except Exception as e:
        error_msg = f"Error processing query: {str(e)}"
        print(f"\nError occurred:")
        print("-" * 50)
        print(error_msg)
        print("="*50 + "\n")
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": error_msg})
        return history

def create_interface():
    """Create Gradio interface"""
    with gr.Blocks(title="Agentic RAG System", theme=gr.themes.Citrus()) as interface:
        gr.Markdown("""
        # 🚀 Agentic RAG System
        
        Upload documents (PDF, DOCX, PPTX, HTML, images, etc.), process web content, repositories, and chat with your documents using Oracle GenAI
        
    
        """)
        
        # Show Oracle DB status
        if ORACLE_DB_AVAILABLE and hasattr(vector_store, 'connection'):
            gr.Markdown("""
            <div style="padding: 10px; background-color: #d4edda; color: #155724; border-radius: 5px; margin-bottom: 15px;">
            ✅ <strong>Oracle DB 23ai</strong> is active and being used for vector storage.
            </div>
            """)
        else:
            gr.Markdown("""
            <div style="padding: 10px; background-color: #f8d7da; color: #721c24; border-radius: 5px; margin-bottom: 15px;">
            ⚠️ <strong>ChromaDB</strong> is being used for vector storage. Oracle DB 23ai is not available.
            </div>
            """)
        
        # Show Oracle GenAI status
        if oracle_genai_agent:
            gr.Markdown("""
            <div style="padding: 10px; background-color: #d4edda; color: #155724; border-radius: 5px; margin-bottom: 15px;">
            ✅ <strong>Oracle GenAI</strong> is available and ready to use.
            </div>
            """)
        else:
            gr.Markdown("""
            <div style="padding: 10px; background-color: #f8d7da; color: #721c24; border-radius: 5px; margin-bottom: 15px;">
            ⚠️ <strong>Oracle GenAI</strong> is not available. Please check your Oracle Cloud configuration.
            </div>
            """)
        
        # Create model choices list for reuse
        model_choices = []
        # Prioritize Oracle GenAI if available
        if oracle_genai_agent:
            model_choices.append("oracle-genai")
        if openai_key:
            model_choices.append("openai")
        # Add Ollama models as fallbacks
        model_choices.extend([
            "qwq",
            "gemma3",
            "llama3.3",
            "phi4",
            "mistral",
            "llava",
            "phi3",
            "deepseek-r1"
        ])
        
        # Create Oracle GenAI model choices if available
        oracle_model_choices = ["Default"]
        if ORACLE_GENAI_AVAILABLE:
            try:
                # Get all available Oracle GenAI models
                all_oracle_models = get_all_model_names()
                oracle_model_choices.extend(all_oracle_models)
            except Exception as e:
                print(f"Error loading Oracle GenAI models: {e}")
        
        # Set default model to Oracle GenAI if available, otherwise first available model
        default_model = "oracle-genai" if oracle_genai_agent else (model_choices[0] if model_choices else "qwq")
        
        
        # Document Processing Tab
        with gr.Tab("Document Processing"):
            with gr.Row():
                with gr.Column():
                    pdf_file = gr.File(label="Upload Document (PDF, DOCX, PPTX, HTML, images, etc.)")
                    pdf_button = gr.Button("Process Document")
                    pdf_output = gr.Textbox(label="Document Processing Output")
                    
                with gr.Column():
                    url_input = gr.Textbox(label="Enter URL")
                    url_button = gr.Button("Process URL")
                    url_output = gr.Textbox(label="URL Processing Output")
                    
                with gr.Column():
                    repo_input = gr.Textbox(label="Enter Repository Path or URL")
                    repo_button = gr.Button("Process Repository")
                    repo_output = gr.Textbox(label="Repository Processing Output")
            
            # Document Processing Instructions
            gr.Markdown("""
            ### How to Use Document Processing:
            - **Upload documents** (PDF, DOCX, PPTX, HTML, images, etc.) using the file uploader
            - **Process web content** by entering URLs
            - **Process repositories** by entering paths or GitHub URLs
            - All processed content is added to the knowledge base
            """)
        
        # Define collection choices once to ensure consistency
        collection_choices = [
            "Document Collection",
            "Repository Collection", 
            "Web Knowledge Base",
            "General Knowledge"
        ]
        
        with gr.Tab("Standard Chat Interface"):
            with gr.Row():
                with gr.Column(scale=1):
                    standard_agent_dropdown = gr.Dropdown(
                        choices=model_choices,
                        value=default_model if default_model in model_choices else model_choices[0] if model_choices else None,
                        label="Select Agent"
                    )
                with gr.Column(scale=1):
                    standard_oracle_model_dropdown = gr.Dropdown(
                        choices=oracle_model_choices,
                        value="Default",
                        label="Oracle GenAI Model",
                        info="Select specific Oracle GenAI model (only applies when Oracle GenAI agent is selected)",
                        visible=oracle_genai_agent is not None
                    )
                with gr.Column(scale=1):
                    standard_collection_dropdown = gr.Dropdown(
                        choices=collection_choices,
                        value=collection_choices[0],
                        label="Select Knowledge Base",
                        info="Choose which knowledge base to use for answering questions"
                    )
            gr.Markdown("""
            > **Collection Selection**: 
            > - This interface ALWAYS uses the selected collection without performing query analysis.
            > - "Document Collection": Will ALWAYS search the uploaded documents (PDF, DOCX, PPTX, etc.) regardless of query type.
            > - "Repository Collection": Will ALWAYS search the repository code regardless of query type.
            > - "Web Knowledge Base": Will ALWAYS search web content regardless of query type.
            > - "General Knowledge": Will ALWAYS use the model's built-in knowledge without searching collections.
            """)
            standard_chatbot = gr.Chatbot(height=400, type='messages')
            with gr.Row():
                standard_msg = gr.Textbox(label="Your Message", scale=9)
                standard_send = gr.Button("Send", scale=1)
            standard_clear = gr.Button("Clear Chat")
            
            # Standard Chat Interface Instructions
            gr.Markdown("""
            ### How to Use Standard Chat Interface:
            - **Quick responses** without detailed reasoning steps
            - Select your preferred agent (Oracle GenAI recommended if configured)
            - Select which knowledge collection to query:
              - **Document Collection**: Always searches uploaded documents (PDF, DOCX, PPTX, etc.)
              - **Repository Collection**: Always searches code repositories
              - **Web Knowledge Base**: Always searches web content
              - **General Knowledge**: Uses the model's built-in knowledge without searching collections
            """)

        with gr.Tab("Chain of Thought Chat Interface"):
            with gr.Row():
                with gr.Column(scale=1):
                    cot_agent_dropdown = gr.Dropdown(
                        choices=model_choices,
                        value=default_model if default_model in model_choices else model_choices[0] if model_choices else None,
                        label="Select Agent"
                    )
                with gr.Column(scale=1):
                    cot_oracle_model_dropdown = gr.Dropdown(
                        choices=oracle_model_choices,
                        value="Default",
                        label="Oracle GenAI Model",
                        info="Select specific Oracle GenAI model (only applies when Oracle GenAI agent is selected)",
                        visible=oracle_genai_agent is not None
                    )
                with gr.Column(scale=1):
                    cot_collection_dropdown = gr.Dropdown(
                        choices=collection_choices,
                        value=collection_choices[0],
                        label="Select Knowledge Base",
                        info="Choose which knowledge base to use for answering questions"
                    )
            gr.Markdown("""
            > **Collection Selection**: 
            > - When a specific collection is selected, the system will ALWAYS use that collection without analysis:
            >   - "Document Collection": Will ALWAYS search the uploaded documents.
            >   - "Repository Collection": Will ALWAYS search the repository code.
            >   - "Web Knowledge Base": Will ALWAYS search web content.
            >   - "General Knowledge": Will ALWAYS use the model's built-in knowledge.
            > - This interface shows step-by-step reasoning and may perform query analysis when needed.
            """)
            cot_chatbot = gr.Chatbot(height=400, type='messages')
            with gr.Row():
                cot_msg = gr.Textbox(label="Your Message", scale=9)
                cot_send = gr.Button("Send", scale=1)
            cot_clear = gr.Button("Clear Chat")
            
            # Chain of Thought Interface Instructions
            gr.Markdown("""
            ### How to Use Chain of Thought Interface:
            - **Detailed responses** with step-by-step reasoning
            - See the planning, research, reasoning, and synthesis steps
            - Great for complex queries or when you want to understand the reasoning process
            - May take longer but provides more detailed and thorough answers
            - Same collection selection options as the Standard Chat Interface
            """)
        
        # Event handlers
        pdf_button.click(process_document_file, inputs=[pdf_file], outputs=[pdf_output])
        url_button.click(process_url, inputs=[url_input], outputs=[url_output])
        repo_button.click(process_repo, inputs=[repo_input], outputs=[repo_output])
        
        
        # Add event handlers to show/hide Oracle model dropdown based on agent selection
        def update_oracle_model_visibility(agent_type):
            return gr.update(visible=(agent_type == "oracle-genai"))
        
        standard_agent_dropdown.change(
            update_oracle_model_visibility,
            inputs=[standard_agent_dropdown],
            outputs=[standard_oracle_model_dropdown]
        )
        
        cot_agent_dropdown.change(
            update_oracle_model_visibility,
            inputs=[cot_agent_dropdown],
            outputs=[cot_oracle_model_dropdown]
        )
        
        # Standard chat handlers
        standard_msg.submit(
            chat,
            inputs=[
                standard_msg,
                standard_chatbot,
                standard_agent_dropdown,
                gr.State(False),  # use_cot=False
                standard_collection_dropdown,
                standard_oracle_model_dropdown
            ],
            outputs=[standard_chatbot]
        )
        standard_send.click(
            chat,
            inputs=[
                standard_msg,
                standard_chatbot,
                standard_agent_dropdown,
                gr.State(False),  # use_cot=False
                standard_collection_dropdown,
                standard_oracle_model_dropdown
            ],
            outputs=[standard_chatbot]
        )
        standard_clear.click(lambda: None, None, standard_chatbot, queue=False)
        
        # CoT chat handlers
        cot_msg.submit(
            chat,
            inputs=[
                cot_msg,
                cot_chatbot,
                cot_agent_dropdown,
                gr.State(True),  # use_cot=True
                cot_collection_dropdown,
                cot_oracle_model_dropdown
            ],
            outputs=[cot_chatbot]
        )
        cot_send.click(
            chat,
            inputs=[
                cot_msg,
                cot_chatbot,
                cot_agent_dropdown,
                gr.State(True),  # use_cot=True
                cot_collection_dropdown,
                cot_oracle_model_dropdown
            ],
            outputs=[cot_chatbot]
        )
        cot_clear.click(lambda: None, None, cot_chatbot, queue=False)
        
    
    return interface

def main():
    # Check configuration
    try:
        import ollama
        try:
            # Check if Ollama is running and list available models
            models = ollama.list().models
            available_models = [model.model for model in models]
            
            # Check if any default models are available
            if "qwen2" not in available_models and "qwen2:latest" not in available_models and \
               "llama3" not in available_models and "llama3:latest" not in available_models and \
               "phi3" not in available_models and "phi3:latest" not in available_models:
                print("⚠️ Warning: Ollama is running but no default models (qwen2, llama3, phi3) are available.")
                print("Please download a model through the Model Management tab or run:")
                print("    ollama pull qwen2")
                print("    ollama pull llama3")
                print("    ollama pull phi3")
            else:
                available_default_models = []
                for model in ["qwen2", "llama3", "phi3"]:
                    if model in available_models or f"{model}:latest" in available_models:
                        available_default_models.append(model)
                
                print(f"✅ Ollama is running with available default models: {', '.join(available_default_models)}")
                print(f"All available models: {', '.join(available_models)}")
        except Exception as e:
            print(f"⚠️ Warning: Ollama is installed but not running or encountered an error: {str(e)}")
            print("Please start Ollama before using the interface.")
    except ImportError:
        print("⚠️ Warning: Ollama package not installed. Please install with: pip install ollama")
        
    if not hf_token and not openai_key:
        print("⚠️ Warning: Neither HuggingFace token nor OpenAI key found. Using Ollama only.")
    
    # Launch interface
    interface = create_interface()
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        inbrowser=True
    )


if __name__ == "__main__":
    main() 