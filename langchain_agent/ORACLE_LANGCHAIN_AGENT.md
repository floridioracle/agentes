# Oracle AI LangChain Agent

A comprehensive LangChain agent implementation powered by Oracle Database 23ai and Oracle GenAI services, designed for enterprise-grade conversational AI and document processing.

## 🌟 Features

### Core Capabilities
- **🤖 Advanced Conversational AI**: Powered by Oracle GenAI services with Chain of Thought reasoning
- **🔍 Semantic Search**: Oracle AI Vector Search for intelligent document retrieval
- **📄 Multi-Format Processing**: Support for PDF, DOCX, PPTX, HTML, images, Markdown, CSV, and more
- **🏢 Enterprise Integration**: Native Oracle Database 23ai integration with enterprise security
- **🧠 Persistent Memory**: Conversation history management with context awareness
- **🔧 Tool Integration**: Extensible tool framework for custom capabilities

### Oracle AI Integration
- **Oracle Database 23ai**: Vector storage with enterprise-grade performance
- **Oracle GenAI Services**: Cohere Command R+, Meta Llama 3.1 70B models
- **Oracle AI Vector Search**: HNSW and IVF indexing for optimal performance
- **Oracle Text Processing**: Advanced document chunking and summarization

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Oracle LangChain Agent                      │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐            │
│  │   Chat      │  │ Document    │  │  Vector     │            │
│  │ Interface   │  │ Processing  │  │  Search     │            │
│  └─────────────┘  └─────────────┘  └─────────────┘            │
├─────────────────────────────────────────────────────────────────┤
│                    LangChain Framework                         │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐            │
│  │   Agent     │  │    Tools    │  │   Memory    │            │
│  │ Executor    │  │  Framework  │  │ Management  │            │
│  └─────────────┘  └─────────────┘  └─────────────┘            │
├─────────────────────────────────────────────────────────────────┤
│                     Oracle AI Services                        │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐            │
│  │ Oracle DB   │  │ Oracle      │  │ Oracle      │            │
│  │ 23ai Vector │  │ GenAI LLM   │  │ Embeddings  │            │
│  └─────────────┘  └─────────────┘  └─────────────┘            │
└─────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Installation

```bash
# Install required packages
pip install -r requirements.txt

# Install Oracle LangChain (if not already included)
pip install langchain-oracledb
```

### 2. Configuration

Ensure your `config.yaml` contains the Oracle configuration:

```yaml
# Oracle DB Configuration
ORACLE_DB_USERNAME: "ADMIN"
ORACLE_DB_PASSWORD: "your_password"
ORACLE_DB_DSN: "rag_high"
ORACLE_DB_WALLET_LOCATION: "./wallet"
ORACLE_DB_WALLET_PASSWORD: "your_wallet_password"

# Oracle Cloud Infrastructure Configuration
OCI_COMPARTMENT_ID: "ocid1.compartment.oc1..your_compartment_id"
OCI_CONFIG_PROFILE: "DEFAULT"
OCI_GENAI_ENDPOINT: "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com"
OCI_MODEL_ID: "ocid1.generativeaimodel.oc1..your_model_id"

# HuggingFace Configuration (optional)
HUGGING_FACE_HUB_TOKEN: "your_hf_token"
```

### 3. Setup Oracle Credentials

```bash
# Run the setup script to configure Oracle credentials
python setup_oracle_credentials.py
```

### 4. Launch the Agent

#### Command Line Interface
```bash
python oracle_langchain_agent.py
```

#### Gradio Web Interface
```bash
python gradio_oracle_agent.py
```

## 📖 Usage Examples

### Basic Chat
```python
from oracle_langchain_agent import OracleLangchainAgent

# Initialize agent
agent = OracleLangchainAgent()

# Chat with the agent
response = agent.chat("What is Oracle AI Vector Search?")
print(response)
```

### Document Processing
```python
# Process a single document
result = agent.add_documents_from_directory("./documents", formats=["pdf", "docx"])
print(f"Processed {result['processed_files']} files")

# Create vector index for better performance
agent.create_vector_index("my_index", "HNSW")
```

### Advanced Usage
```python
# Get conversation history
history = agent.get_conversation_history()

# Clear conversation memory
agent.clear_conversation_history()

# Close connections
agent.close()
```

## 🛠️ Available Tools

The agent comes with built-in tools:

### 1. Document Search Tool
- **Name**: `search_documents`
- **Description**: Search for relevant documents in the knowledge base
- **Usage**: Automatically used during conversations for context retrieval

### 2. Document Processing Tool
- **Name**: `process_document`
- **Description**: Process and add documents to the knowledge base
- **Formats**: PDF, DOCX, PPTX, HTML, images, Markdown, CSV, etc.

### 3. Content Summarization Tool
- **Name**: `summarize_content`
- **Description**: Generate summaries of content using Oracle AI or LLM
- **Features**: Configurable summary levels and languages

## 🔧 Configuration Options

### Embedding Providers
```python
# Oracle GenAI (recommended)
embedder_params = {
    "provider": "ocigenai",
    "credential_name": "OCI_CRED",
    "model": "cohere.embed-multilingual-v3.0"
}

# Database ONNX model (offline)
embedder_params = {
    "provider": "database",
    "model": "demo_model"
}

# HuggingFace (external)
embedder_params = {
    "provider": "huggingface",
    "credential_name": "HF_CRED",
    "model": "sentence-transformers/all-MiniLM-L6-v2"
}
```

### Vector Store Options
```python
# Distance strategies
DistanceStrategy.DOT_PRODUCT    # Default, fastest
DistanceStrategy.COSINE         # Normalized similarity
DistanceStrategy.EUCLIDEAN      # L2 distance
DistanceStrategy.MAX_INNER_PRODUCT  # Maximum inner product
```

### Index Types
```python
# HNSW Index (recommended for most cases)
agent.create_vector_index("hnsw_idx", "HNSW")

# IVF Index (for very large datasets)
agent.create_vector_index("ivf_idx", "IVF")
```

## 🔐 Security Features

### Enterprise Security
- **Oracle Database Security**: Row-level security, encryption at rest
- **Credential Management**: Secure credential storage in Oracle Database
- **Network Security**: Oracle wallet-based authentication
- **Data Privacy**: On-premises processing with Oracle Database embeddings

### Access Control
- **User Authentication**: Oracle Database user management
- **Role-Based Access**: Database-level permissions
- **Audit Trail**: Complete operation logging

## 📊 Performance Optimization

### Vector Indexing
```python
# Create HNSW index for fast similarity search
agent.create_vector_index("performance_idx", "HNSW")

# Monitor index performance
with agent.connection.cursor() as cursor:
    cursor.execute("SELECT * FROM USER_VECTOR_INDEXES")
    indexes = cursor.fetchall()
```

### Memory Management
```python
# Configure conversation memory window
agent.memory = ConversationBufferWindowMemory(
    memory_key="chat_history",
    return_messages=True,
    k=20  # Keep last 20 exchanges
)
```

### Batch Processing
```python
# Process multiple directories
directories = ["./docs", "./pdfs", "./presentations"]
for directory in directories:
    result = agent.add_documents_from_directory(directory)
    print(f"Processed {directory}: {result}")
```

## 🐛 Troubleshooting

### Common Issues

#### 1. Oracle Connection Issues
```bash
# Check wallet configuration
ls -la ./wallet/
# Ensure tnsnames.ora and sqlnet.ora are present

# Test connection
python -c "import oracledb; conn = oracledb.connect(user='ADMIN', password='pwd', dsn='rag_high'); print('Connected!')"
```

#### 2. Credential Setup Issues
```bash
# Run credential setup
python setup_oracle_credentials.py

# Check OCI config
cat ~/.oci/config
```

#### 3. Memory Issues
```python
# Reduce memory window size
agent.memory.k = 5

# Clear conversation history
agent.clear_conversation_history()
```

#### 4. Performance Issues
```python
# Create vector indexes
agent.create_vector_index("perf_idx", "HNSW")

# Use smaller chunk sizes
processor = DocumentProcessor(chunk_size=500)
```

### Logging and Debugging
```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Enable verbose mode
agent.agent_executor.verbose = True
```

## 🔄 Integration with Existing System

### With Gradio App
```python
# Replace existing agent in gradio_app.py
from oracle_langchain_agent import OracleLangchainAgent

# Initialize in your Gradio interface
oracle_agent = OracleLangchainAgent()
```

### With FastAPI
```python
from fastapi import FastAPI
from oracle_langchain_agent import OracleLangchainAgent

app = FastAPI()
agent = OracleLangchainAgent()

@app.post("/chat")
async def chat_endpoint(message: str):
    response = agent.chat(message)
    return {"response": response}
```

## 📈 Monitoring and Analytics

### Conversation Analytics
```python
# Get conversation statistics
history = agent.get_conversation_history()
print(f"Total conversations: {len(history)}")

# Export conversation data
import json
with open("conversations.json", "w") as f:
    json.dump(history, f, indent=2)
```

### Performance Metrics
```python
# Monitor database performance
with agent.connection.cursor() as cursor:
    cursor.execute("""
        SELECT table_name, num_rows 
        FROM user_tables 
        WHERE table_name LIKE '%VECTOR%'
    """)
    stats = cursor.fetchall()
    print("Vector table statistics:", stats)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is part of the Agentic RAG system and follows the same licensing terms.

## 🆘 Support

For support and questions:
1. Check the troubleshooting section
2. Review Oracle Database 23ai documentation
3. Consult LangChain documentation
4. Open an issue in the repository

---

**Built with ❤️ using Oracle Database 23ai, Oracle GenAI, and LangChain**
