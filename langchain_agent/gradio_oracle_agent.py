"""
Gradio Interface for Oracle LangChain Agent
==========================================

This script provides a Gradio web interface for the Oracle LangChain Agent,
integrating it with the existing agentic RAG system. It offers:

- Chat interface with the Oracle AI agent
- Document upload and processing
- Conversation history management
- Real-time status updates

Usage:
    python gradio_oracle_agent.py
"""

import gradio as gr
import os
import json
from datetime import datetime
from typing import List, Tuple, Optional
import logging

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from langchain_agent.oracle_langchain_agent import OracleLangchainAgent

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global agent instance
agent = None


def initialize_agent():
    """Initialize the Oracle LangChain agent."""
    global agent
    try:
        if agent is None:
            agent = OracleLangchainAgent()
            logger.info("✅ Oracle LangChain Agent initialized")
        return "✅ Agent initialized successfully!"
    except Exception as e:
        error_msg = f"❌ Failed to initialize agent: {e}"
        logger.error(error_msg)
        return error_msg


def chat_with_agent(message: str, history: List[Tuple[str, str]]) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Chat with the Oracle LangChain agent.
    
    Args:
        message: User message
        history: Chat history
        
    Returns:
        Tuple of (response, updated_history)
    """
    global agent
    
    if agent is None:
        init_result = initialize_agent()
        if "❌" in init_result:
            return init_result, history
    
    try:
        # Get response from agent
        response = agent.chat(message)
        
        # Update history
        history.append((message, response))
        
        return "", history
        
    except Exception as e:
        error_response = f"❌ Error: {e}"
        history.append((message, error_response))
        return "", history


def process_uploaded_file(file_path: str) -> str:
    """
    Process an uploaded file and add it to the knowledge base.
    
    Args:
        file_path: Path to uploaded file
        
    Returns:
        Processing result message
    """
    global agent
    
    if agent is None:
        return "❌ Agent not initialized. Please initialize first."
    
    if not file_path:
        return "❌ No file uploaded."
    
    try:
        # Find the process_document tool
        process_tool = None
        for tool in agent.agent_executor.tools:
            if tool.name == 'process_document':
                process_tool = tool
                break
        
        if process_tool:
            result = process_tool.func(file_path)
            return f"✅ {result}"
        else:
            return "❌ Document processing tool not found"
        
    except Exception as e:
        error_msg = f"❌ Error processing file: {e}"
        logger.error(error_msg)
        return error_msg


def process_directory(directory_path: str, file_formats: str) -> str:
    """
    Process all documents in a directory.
    
    Args:
        directory_path: Path to directory
        file_formats: Comma-separated list of file formats
        
    Returns:
        Processing result message
    """
    global agent
    
    if agent is None:
        return "❌ Agent not initialized. Please initialize first."
    
    if not directory_path or not os.path.exists(directory_path):
        return "❌ Invalid directory path."
    
    try:
        # Parse file formats
        formats = None
        if file_formats.strip():
            formats = [fmt.strip() for fmt in file_formats.split(',')]
        
        # Process directory
        result = agent.add_documents_from_directory(directory_path, formats)
        
        if result['status'] == 'success':
            return f"✅ Successfully processed {result['processed_files']} files with {result['total_chunks']} total chunks."
        else:
            return f"❌ Processing failed: {result.get('error', 'Unknown error')}"
            
    except Exception as e:
        error_msg = f"❌ Error processing directory: {e}"
        logger.error(error_msg)
        return error_msg


def create_vector_index() -> str:
    """Create a vector index for improved search performance."""
    global agent
    
    if agent is None:
        return "❌ Agent not initialized. Please initialize first."
    
    try:
        success = agent.create_vector_index()
        if success:
            return "✅ Vector index created successfully!"
        else:
            return "⚠️ Vector index creation not supported with current setup."
            
    except Exception as e:
        error_msg = f"❌ Error creating vector index: {e}"
        logger.error(error_msg)
        return error_msg


def get_conversation_history() -> str:
    """Get the current conversation history."""
    global agent
    
    if agent is None:
        return "❌ Agent not initialized."
    
    try:
        history = agent.get_conversation_history()
        if not history:
            return "No conversation history available."
        
        formatted_history = []
        for entry in history:
            role = "👤 User" if entry["role"] == "user" else "🤖 Assistant"
            formatted_history.append(f"{role}: {entry['content'][:200]}...")
        
        return "\n\n".join(formatted_history)
        
    except Exception as e:
        return f"❌ Error retrieving history: {e}"


def clear_conversation_history() -> str:
    """Clear the conversation history."""
    global agent
    
    if agent is None:
        return "❌ Agent not initialized."
    
    try:
        agent.clear_conversation_history()
        return "✅ Conversation history cleared!"
        
    except Exception as e:
        return f"❌ Error clearing history: {e}"


def get_agent_status() -> str:
    """Get the current status of the agent."""
    global agent
    
    if agent is None:
        return "❌ Agent not initialized"
    
    try:
        status_info = []
        status_info.append("✅ Agent Status: Active")
        
        # Check database connection
        if agent.connection:
            status_info.append("✅ Database: Connected")
        else:
            status_info.append("❌ Database: Disconnected")
        
        # Check embeddings
        if agent.embedder:
            status_info.append("✅ Embeddings: Available")
        else:
            status_info.append("❌ Embeddings: Not available")
        
        # Check LLM
        if agent.llm:
            status_info.append("✅ LLM: Available")
        else:
            status_info.append("❌ LLM: Not available")
        
        # Check vector store
        if agent.vector_store:
            status_info.append("✅ Vector Store: Available")
        else:
            status_info.append("❌ Vector Store: Not available")
        
        return "\n".join(status_info)
        
    except Exception as e:
        return f"❌ Error checking status: {e}"


def create_gradio_interface():
    """Create the Gradio interface."""
    
    # Custom CSS for better styling
    css = """
    .gradio-container {
        max-width: 1200px !important;
    }
    .chat-container {
        height: 500px !important;
    }
    .status-box {
        background-color: #f0f0f0;
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }
    """
    
    with gr.Blocks(css=css, title="Oracle AI LangChain Agent") as interface:
        gr.Markdown("""
        # 🤖 Oracle AI LangChain Agent
        
        Advanced conversational AI powered by Oracle Database 23ai and Oracle GenAI services.
        
        ## Features
        - 🔍 Semantic search across documents
        - 📄 Multi-format document processing (PDF, DOCX, PPTX, HTML, etc.)
        - 🧠 Chain of Thought reasoning
        - 💾 Persistent conversation memory
        - 🏢 Enterprise-grade Oracle integration
        """)
        
        with gr.Tab("💬 Chat"):
            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        label="Oracle AI Agent",
                        height=500,
                        elem_classes=["chat-container"]
                    )
                    msg = gr.Textbox(
                        label="Your Message",
                        placeholder="Ask me anything about your documents...",
                        lines=2
                    )
                    
                    with gr.Row():
                        send_btn = gr.Button("Send 📤", variant="primary")
                        clear_btn = gr.Button("Clear Chat 🧹", variant="secondary")
                
                with gr.Column(scale=1):
                    status_display = gr.Textbox(
                        label="Agent Status",
                        value="Initializing...",
                        interactive=False,
                        lines=8,
                        elem_classes=["status-box"]
                    )
                    refresh_status_btn = gr.Button("Refresh Status 🔄")
                    
                    gr.Markdown("### Quick Actions")
                    init_btn = gr.Button("Initialize Agent 🚀", variant="primary")
                    index_btn = gr.Button("Create Vector Index 📊")
        
        with gr.Tab("📄 Document Processing"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Upload Single File")
                    file_upload = gr.File(
                        label="Upload Document",
                        file_types=[".pdf", ".docx", ".pptx", ".txt", ".md", ".html", ".csv"]
                    )
                    upload_btn = gr.Button("Process File 📄", variant="primary")
                    upload_result = gr.Textbox(label="Upload Result", lines=3)
                
                with gr.Column():
                    gr.Markdown("### Process Directory")
                    dir_path = gr.Textbox(
                        label="Directory Path",
                        placeholder="Enter path to directory containing documents..."
                    )
                    file_formats = gr.Textbox(
                        label="File Formats (optional)",
                        placeholder="pdf,docx,txt (leave empty for all supported formats)",
                        value=""
                    )
                    process_dir_btn = gr.Button("Process Directory 📁", variant="primary")
                    dir_result = gr.Textbox(label="Directory Processing Result", lines=3)
        
        with gr.Tab("📊 History & Management"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Conversation History")
                    history_display = gr.Textbox(
                        label="Recent Conversations",
                        lines=15,
                        interactive=False
                    )
                    
                    with gr.Row():
                        view_history_btn = gr.Button("View History 📋")
                        clear_history_btn = gr.Button("Clear History 🗑️", variant="secondary")
                    
                    history_result = gr.Textbox(label="Action Result", lines=2)
        
        # Event handlers
        def submit_message(message, history):
            return chat_with_agent(message, history)
        
        # Chat events
        send_btn.click(
            submit_message,
            inputs=[msg, chatbot],
            outputs=[msg, chatbot]
        )
        
        msg.submit(
            submit_message,
            inputs=[msg, chatbot],
            outputs=[msg, chatbot]
        )
        
        clear_btn.click(
            lambda: ([], "✅ Chat cleared!"),
            outputs=[chatbot, status_display]
        )
        
        # Status events
        init_btn.click(
            initialize_agent,
            outputs=[status_display]
        )
        
        refresh_status_btn.click(
            get_agent_status,
            outputs=[status_display]
        )
        
        index_btn.click(
            create_vector_index,
            outputs=[status_display]
        )
        
        # File processing events
        upload_btn.click(
            process_uploaded_file,
            inputs=[file_upload],
            outputs=[upload_result]
        )
        
        process_dir_btn.click(
            process_directory,
            inputs=[dir_path, file_formats],
            outputs=[dir_result]
        )
        
        # History events
        view_history_btn.click(
            get_conversation_history,
            outputs=[history_display]
        )
        
        clear_history_btn.click(
            clear_conversation_history,
            outputs=[history_result]
        )
        
        # Initialize status on load
        interface.load(
            get_agent_status,
            outputs=[status_display]
        )
    
    return interface


def main():
    """Main function to launch the Gradio interface."""
    try:
        # Create and launch interface
        interface = create_gradio_interface()
        
        print("🚀 Starting Oracle AI LangChain Agent Interface...")
        print("📱 Access the interface at: http://localhost:7860")
        
        interface.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            debug=True
        )
        
    except KeyboardInterrupt:
        print("\n👋 Shutting down...")
    except Exception as e:
        print(f"❌ Error launching interface: {e}")
    finally:
        # Cleanup
        global agent
        if agent:
            agent.close()


if __name__ == "__main__":
    main()
