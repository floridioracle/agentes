import os
from typing import List, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import uuid

from pdf_processor import PDFProcessor
from OraDBVectorStore import OraDBVectorStore
from store import VectorStore
from local_rag_agent import LocalRAGAgent
from rag_agent import RAGAgent
from oracle_genai_agent import OracleGenAIAgent

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="Agentic RAG API",
    description="API for processing PDFs and answering queries using an agentic RAG system",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components with fallback
pdf_processor = PDFProcessor()

# Try Oracle DB first, fallback to ChromaDB if it fails
try:
    print("Attempting to connect to Oracle DB...")
    vector_store = OraDBVectorStore()
    print("✅ Successfully connected to Oracle DB vector store")
    vector_store_type = "oracle"
except Exception as e:
    print(f"❌ Oracle DB connection failed: {str(e)}")
    print("🔄 Falling back to ChromaDB...")
    try:
        vector_store = VectorStore()
        print("✅ Successfully connected to ChromaDB vector store")
        vector_store_type = "chromadb"
    except Exception as e2:
        print(f"❌ ChromaDB initialization failed: {str(e2)}")
        raise Exception("Failed to initialize any vector store")

# Check for Ollama availability
try:
    import ollama
    ollama_available = True
    print("\nOllama is available. You can use Ollama models for RAG.")
except ImportError:
    ollama_available = False
    print("\nOllama not installed. You can install it with: pip install ollama")

# Check for Oracle GenAI availability
try:
    import oci
    oracle_genai_available = True
    print("\nOracle GenAI is available. You can use Oracle models for RAG.")
except ImportError:
    oracle_genai_available = False
    print("\nOracle GenAI not available. Install with: pip install oci")

# Initialize RAG agent - use OpenAI if API key is available, otherwise use local model, Ollama, or Oracle GenAI
openai_api_key = os.getenv("OPENAI_API_KEY")
if openai_api_key:
    print("\nUsing OpenAI GPT-4 for RAG...")
    rag_agent = RAGAgent(vector_store=vector_store, openai_api_key=openai_api_key)
else:
    # Try to use local Mistral model first
    try:
        print("\nTrying to use local Mistral model...")
        rag_agent = LocalRAGAgent(vector_store=vector_store)
        print("Successfully initialized local Mistral model.")
    except Exception as e:
        print(f"\nFailed to initialize local Mistral model: {str(e)}")
        
        # Fall back to Ollama if Mistral fails and Ollama is available
        if ollama_available:
            try:
                print("\nFalling back to Ollama with llama3 model...")
                rag_agent = LocalRAGAgent(vector_store=vector_store, model_name="ollama:llama3")
                print("Successfully initialized Ollama with llama3 model.")
            except Exception as e:
                print(f"\nFailed to initialize Ollama: {str(e)}")
                
                # Fall back to Oracle GenAI if available
                if oracle_genai_available:
                    try:
                        print("\nFalling back to Oracle GenAI...")
                        rag_agent = OracleGenAIAgent(vector_store=vector_store)
                        print("Successfully initialized Oracle GenAI.")
                    except Exception as e2:
                        print(f"\nFailed to initialize Oracle GenAI: {str(e2)}")
                        print("No available models. Please check your configuration.")
                        raise e2
                else:
                    print("\nNo available models. Please check your configuration.")
                    raise e
        else:
            # Fall back to Oracle GenAI if available
            if oracle_genai_available:
                try:
                    print("\nFalling back to Oracle GenAI...")
                    rag_agent = OracleGenAIAgent(vector_store=vector_store)
                    print("Successfully initialized Oracle GenAI.")
                except Exception as e2:
                    print(f"\nFailed to initialize Oracle GenAI: {str(e2)}")
                    print("No available models. Please check your configuration.")
                    raise e2
            else:
                print("\nNo available models. Please check your configuration.")
                raise e

class QueryRequest(BaseModel):
    query: str
    use_cot: bool = False
    model: Optional[str] = None  # Allow specifying model in the request

class QueryResponse(BaseModel):
    answer: str
    reasoning: Optional[str] = None
    context: List[dict]

@app.get("/status")
async def get_status():
    """Get the current vector store status"""
    return {
        "vector_store": vector_store_type,
        "oracle_db_available": vector_store_type == "oracle",
        "chromadb_fallback": vector_store_type == "chromadb"
    }

@app.post("/upload/pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload and process a PDF file"""
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be a PDF")
    
    try:
        # Save the uploaded file temporarily
        temp_path = f"temp_{uuid.uuid4()}.pdf"
        with open(temp_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Process the PDF
        chunks, document_id = pdf_processor.process_pdf(temp_path)
        
        # Add chunks to vector store
        vector_store.add_pdf_chunks(chunks, document_id=document_id)
        
        # Clean up
        os.remove(temp_path)
        
        return {
            "message": "PDF processed successfully",
            "document_id": document_id,
            "chunks_processed": len(chunks)
        }
        
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Process a query using the RAG agent"""
    try:
        # Determine which model to use
        if request.model:
            if request.model.startswith("ollama:") and ollama_available:
                # Use specified Ollama model
                rag_agent = LocalRAGAgent(vector_store=vector_store, model_name=request.model, use_cot=request.use_cot)
            elif request.model == "openai" and openai_api_key:
                # Use OpenAI
                rag_agent = RAGAgent(vector_store=vector_store, openai_api_key=openai_api_key, use_cot=request.use_cot)
            elif request.model == "oracle":
                # Use Oracle GenAI
                rag_agent = OracleGenAIAgent(vector_store=vector_store, use_cot=request.use_cot)
            else:
                # Use default local model
                rag_agent = LocalRAGAgent(vector_store=vector_store, use_cot=request.use_cot)
        else:
            # Reinitialize agent with CoT setting using default model
            if openai_api_key:
                rag_agent = RAGAgent(vector_store=vector_store, openai_api_key=openai_api_key, use_cot=request.use_cot)
            else:
                # Try local Mistral first
                try:
                    rag_agent = LocalRAGAgent(vector_store=vector_store, use_cot=request.use_cot)
                except Exception as e:
                    print(f"Failed to initialize local Mistral model: {str(e)}")
                    # Fall back to Ollama if available
                    if ollama_available:
                        try:
                            rag_agent = LocalRAGAgent(vector_store=vector_store, model_name="ollama:llama3", use_cot=request.use_cot)
                        except Exception as e2:
                            print(f"Failed to initialize Ollama: {str(e2)}")
                            # Fall back to Oracle GenAI if available
                            if oracle_genai_available:
                                try:
                                    rag_agent = OracleGenAIAgent(vector_store=vector_store, use_cot=request.use_cot)
                                except Exception as e3:
                                    raise Exception(f"Failed to initialize any model: {str(e3)}")
                            else:
                                raise Exception(f"Failed to initialize any model: {str(e2)}")
                    else:
                        # Fall back to Oracle GenAI if available
                        if oracle_genai_available:
                            try:
                                rag_agent = OracleGenAIAgent(vector_store=vector_store, use_cot=request.use_cot)
                            except Exception as e3:
                                raise Exception(f"Failed to initialize any model: {str(e3)}")
                        else:
                            raise e
            
        response = rag_agent.process_query(request.query)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 