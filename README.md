# Agentic RAG System

## Introduction

An intelligent RAG (Retrieval Augmented Generation) system powered by **Oracle Database 23ai** and **Oracle GenAI services**. The system processes multiple document formats (PDF, DOCX, PPTX, HTML, images, Markdown, CSV, and more) using advanced AI capabilities to intelligently route queries and generate responses from your knowledge base.


The system has the following features:

- **🏢 Enterprise Oracle Integration**: Oracle Database 23ai for high-performance vector storage and Oracle GenAI services for intelligent responses
- **📄 Multi-Format Document Processing**: Support for PDF, DOCX, PPTX, HTML, images (PNG, JPG, etc.), Markdown, AsciiDoc, CSV, and more using Docling
- **🧠 Intelligent Query Routing**: Automatic collection detection and smart context retrieval
- **🔗 Advanced Chain of Thought (CoT)**: Multi-agent reasoning system with specialized agents for complex queries
- **🚀 FastAPI-based REST API**: Document upload, querying, and status monitoring endpoints
- **🔒 Secure Wallet-based Connections**: Enterprise-grade security for Oracle Autonomous Database
- **📊 Real-time Status Monitoring**: Track system health and active services via API endpoints
- **🎯 Resilient Architecture**: Automatic failover mechanisms for high availability

<img src="img/gradio_1.png" alt="Gradio Interface" width="80%">

<img src="img/gradio_2.png" alt="Gradio Interface" width="80%">

<img src="img/gradio_3.png" alt="Gradio Interface" width="80%">

Here you can find a result of using Chain of Thought (CoT) reasoning:

<img src="img/cot_final_answer.png" alt="CoT output" width="80%">

## 0. Prerequisites and setup

### Prerequisites

- Python 3.8 or higher
- **Oracle Cloud Infrastructure (OCI) Account** with access to:
  - Oracle Database 23ai (Autonomous Database recommended)
  - Oracle GenAI services
- **Oracle Database Wallet** (for Autonomous Database connections)
- **OCI Configuration** (`~/.oci/config`) with proper credentials

### Hardware Requirements

- **Standard CPU machine** - No GPU required!
- **Minimum 4GB RAM** (8GB recommended)
- **Network connectivity** to Oracle Cloud services
- **Storage**: ~1GB for application and dependencies

### Setup

1. Clone the repository and install dependencies:

    ```bash
    git clone 
    cd agentic_rag
    pip install -r requirements.txt
    ```

2. **Configure Oracle Cloud Infrastructure (OCI)**:

   a. Set up your OCI configuration file at `~/.oci/config`:
   ```ini
   [DEFAULT]
   user=ocid1.user.oc1..your_user_ocid
   fingerprint=your_key_fingerprint
   key_file=~/.oci/oci_api_key.pem
   tenancy=ocid1.tenancy.oc1..your_tenancy_ocid
   region=us-chicago-1
   ```

   b. Download your **Oracle Database Wallet** from the Oracle Cloud Console
   
   c. Extract the wallet to a secure location (e.g., `./wallet/`)

3. **Configure the application** by creating a `config.yaml` file:

   ```yaml
   # Oracle Database Configuration
   ORACLE_DB_USERNAME: ADMIN
   ORACLE_DB_PASSWORD: your_database_password
   ORACLE_DB_DSN: your_service_name_high  # From tnsnames.ora
   ORACLE_DB_WALLET_LOCATION: ./wallet
   ORACLE_DB_WALLET_PASSWORD: your_wallet_password

   # Oracle GenAI Configuration
   OCI_CONFIG_FILE: ~/.oci/config
   OCI_PROFILE: DEFAULT
   OCI_COMPARTMENT_ID: ocid1.compartment.oc1..your_compartment_id
   OCI_ENDPOINT: https://inference.generativeai.us-chicago-1.oci.oraclecloud.com
   ORACLE_GENAI_MODEL_ID: cohere.command-r-plus
   ORACLE_GENAI_MAX_TOKENS: 4000
   ORACLE_GENAI_TEMPERATURE: 0.1
   ```

4. **Test your Oracle connections**:

   ```bash
   # Test Oracle Database connection
   python test_oradb.py
   
   # Test Oracle GenAI services
   python oracle_genai_agent.py --query "Hello, can you help me?"
   ```

## 1. Getting Started

🚀 **Ready to go!** The system is now configured to use Oracle's enterprise-grade services. You can launch this solution in three ways:

### 1. Using the Complete REST API

Start the API server:

```bash
python main.py
```

The API will be available at `http://localhost:8000`. You can then use the API endpoints as described in the API Endpoints section below.

### 2. Using the Gradio Interface (Recommended)

The system provides a user-friendly web interface using Gradio, which allows you to:
- **Upload and process multiple document formats**: PDF, DOCX, PPTX, HTML, images, Markdown, CSV, and more
- **Process web content** from URLs
- **Process code repositories** from GitHub or local paths
- **Chat with your documents** using Oracle GenAI services
- **Toggle Chain of Thought reasoning** for complex queries
- **Real-time status monitoring** of Oracle services

To launch the interface:

```bash
python gradio_app.py
```

This will start the Gradio server and automatically open the interface in your default browser at `http://localhost:7860`. The interface has several main tabs:

1. **Model Management**:
   - Monitor Oracle GenAI service status
   - View available Oracle GenAI models
   - Check service connectivity and health

2. **Document Processing**:
   - **Multi-format document upload**: Support for PDF, DOCX, PPTX, HTML, images (PNG, JPG, etc.), Markdown, AsciiDoc, CSV
   - **Web content processing**: Extract and process content from URLs
   - **Repository processing**: Process GitHub repositories or local code directories
   - **Real-time processing status** and results

3. **Chat Interfaces**:
   - **Standard Chat**: Quick responses using Oracle GenAI
   - **Chain of Thought Chat**: Detailed step-by-step reasoning for complex queries
   - **Collection Selection**: Choose which knowledge base to query (Documents, Repositories, Web, or General Knowledge)
   - **Oracle GenAI Model Selection**: Choose from available Oracle GenAI models

Note: The interface automatically uses Oracle's enterprise services:
- **Oracle Database 23ai** for vector storage and retrieval
- **Oracle GenAI services** for intelligent responses
- **Automatic failover** to ensure high availability

### 3. Using Individual Python Components via Command Line

#### Process Documents (Multi-Format Support)

The system now supports multiple document formats using the enhanced DocumentProcessor:

```bash
# Process a single document (PDF, DOCX, PPTX, HTML, images, etc.)
python pdf_processor.py --input path/to/document.pdf --output chunks.json
python pdf_processor.py --input path/to/document.docx --output chunks.json
python pdf_processor.py --input path/to/presentation.pptx --output chunks.json

# Process multiple documents in a directory (all supported formats)
python pdf_processor.py --input path/to/documents/directory --output chunks.json
python pdf_processor.py --input test_documents\image2.png --output chunk_image.json
python pdf_processor.py --input test_documents\agenda1.jpg --output chunk_image_1.json

# Process a document from a URL
python pdf_processor.py --input https://example.com/document.pdf --output chunks.json

# Specify which formats to process
python pdf_processor.py --input path/to/directory --output chunks.json --formats pdf docx pptx html
```

**Supported formats**: PDF, DOCX, PPTX, HTML, images (PNG, JPG, JPEG, GIF, BMP, TIFF, WEBP), Markdown (.md), AsciiDoc (.adoc), CSV

#### Process Websites with Trafilatura

Process a single website and save the content to a JSON file:

```bash
python web_processor.py --input https://example.com --output docs/web_content.json
```

Or, process multiple URLs from a file and save them into a single JSON file:

```bash
python web_processor.py --input urls.txt --output docs/web_content.json
```

#### Manage Vector Store

To add documents to the vector store and query them, run:

```bash
# Add documents from a chunks file, by default to the pdf_collection
python store.py --add chunks.json
# for websites, use the --add-web flag
python store.py --add-web docs/web_content.json

# Query the vector store directly, both pdf and web collections
# llm will make the best decision on which collection to query based upon your input
python store.py --query "your search query"
python local_rag_agent.py --query "your search query"
```

#### Test Oracle DB Vector Store

The system includes a test script to verify Oracle DB connectivity and examine the contents of your collections. This is useful for:
- Checking if Oracle DB is properly configured
- Viewing statistics about your collections
- Inspecting the content stored in each collection
- Testing basic vector search functionality

To run the test:

```bash
# Basic test - checks connection and runs a test query
python test_oradb.py

# Show only collection statistics without inserting test data
python test_oradb.py --stats-only

# Specify a custom query for testing
python test_oradb.py --query "artificial intelligence"
```

The script will:
1. Verify Oracle DB credentials in your `config.yaml` file
2. Test connection to the Oracle DB
3. Display the total number of chunks in each collection (PDF, Web, Repository, General Knowledge)
4. Show content and metadata from the most recently inserted chunk in each collection
5. Unless running with `--stats-only`, insert test data and run a sample vector search

Requirements:
- Oracle DB credentials properly configured in `config.yaml`:
  ```yaml
  ORACLE_DB_USERNAME: ADMIN
  ORACLE_DB_PASSWORD: your_password_here
  ORACLE_DB_DSN: your_connection_string_here
  # For Oracle Autonomous Database with wallet:
  ORACLE_DB_WALLET_LOCATION: /path/to/wallet
  ORACLE_DB_WALLET_PASSWORD: wallet_password
  ```
- The `oracledb` Python package installed

## Oracle Database Integration

The system uses Oracle Database 23ai as the primary vector store with automatic fallback to ChromaDB for resilience. This enterprise-grade integration provides:

### Features
- **High-performance vector search** using Oracle's native vector capabilities
- **Automatic failover** to ChromaDB if Oracle DB is unavailable
- **Secure wallet-based connections** for Oracle Autonomous Database
- **Real-time status monitoring** via `/status` API endpoint
- **Seamless collection management** across both vector stores

### Configuration

#### Oracle Autonomous Database Setup
1. **Download your wallet** from the Oracle Cloud Console
2. **Extract the wallet** to a secure location (e.g., `/path/to/wallet`)
3. **Configure credentials** in `config.yaml`:
   ```yaml
   ORACLE_DB_USERNAME: ADMIN
   ORACLE_DB_PASSWORD: your_password_here
   ORACLE_DB_DSN: your_service_name_high  # Use service name from tnsnames.ora
   ORACLE_DB_WALLET_LOCATION: /path/to/wallet
   ORACLE_DB_WALLET_PASSWORD: wallet_password
   ```

#### On-Premises Oracle Database Setup
For standard Oracle Database connections:
```yaml
ORACLE_DB_USERNAME: your_username
ORACLE_DB_PASSWORD: your_password
ORACLE_DB_DSN: hostname:port/service_name
```

### Fallback Mechanism
The system automatically handles Oracle DB connectivity issues:

1. **Primary**: Attempts to connect to Oracle DB vector store
2. **Fallback**: If Oracle connection fails, switches to ChromaDB
3. **Monitoring**: Use `/status` endpoint to check active vector store
4. **Logging**: All fallback events are logged for troubleshooting

### Vector Store Status
Check which vector store is currently active:
```bash
curl http://localhost:8000/status
```

Response:
```json
{
  "status": "healthy",
  "vector_store": "oracle",
  "models_available": {
    "openai": true,
    "ollama": false,
    "oracle_genai": true
  }
}
```

#### Use RAG Agent

To query documents using Oracle GenAI services:

```bash
# Using Oracle GenAI (default and recommended)
python oracle_genai_agent.py --query "Can you explain the topics covered in the agenda?"

# Using Oracle GenAI with Chain of Thought reasoning
python oracle_genai_agent.py --query "Can you explain the DaGAN Approach proposed in the Depth-Aware Generative Adversarial Network for Talking Head Video Generation article?" --use-cot

# Query specific collections
python oracle_genai_agent.py --query "How to implement a queue?" --collection "Repository Collection"
```

### 4. Complete Pipeline Example

Here's a complete example using Oracle's enterprise services to process documents and query them:

```bash
# 1. Process a multi-format document (PDF, DOCX, PPTX, etc.)
python pdf_processor.py --input example.pdf --output chunks.json
# Or process from URL:
# python pdf_processor.py --input https://arxiv.org/pdf/2203.06605 --output chunks.json

# 2. Add to Oracle Database 23ai vector store
python store.py --add chunks.json

# 3. Query using Oracle GenAI with Chain of Thought
python oracle_genai_agent.py --query "Can you explain the DaGAN Approach proposed in the Depth-Aware Generative Adversarial Network for Talking Head Video Generation article?" --use-cot

# 4. Check system status
curl http://localhost:8000/status
```

**🎯 Result**: The system will use Oracle Database 23ai for high-performance vector search and Oracle GenAI for intelligent, contextual responses with step-by-step reasoning.

## 2. Chain of Thought (CoT) Support

The system implements an advanced multi-agent Chain of Thought system, allowing complex queries to be broken down and processed through multiple specialized agents. This feature enhances the reasoning capabilities of local models, cloud-based models, and Oracle GenAI.

### Multi-Agent System

The CoT system consists of four specialized agents:

1. **Planner Agent**: Breaks down complex queries into clear, manageable steps
2. **Research Agent**: Gathers and analyzes relevant information from knowledge bases
3. **Reasoning Agent**: Applies logical analysis to information and draws conclusions
4. **Synthesis Agent**: Combines multiple pieces of information into a coherent response

### Oracle GenAI Integration

The system includes a dedicated Oracle GenAI agent (`oracle_genai_agent.py`) that provides:

- **Native Oracle GenAI LLM integration** with OCI authentication
- **Full CoT multi-agent support** using Oracle's generative AI models
- **Seamless vector store compatibility** with both Oracle DB and ChromaDB
- **Enterprise security** through OCI configuration and credentials
- **Automatic fallback handling** if Oracle GenAI services are unavailable

#### Oracle GenAI Configuration

To use Oracle GenAI, configure your `config.yaml`:
```yaml
# Oracle Cloud Infrastructure (OCI) Configuration
OCI_CONFIG_FILE: ~/.oci/config
OCI_PROFILE: DEFAULT
OCI_COMPARTMENT_ID: ocid1.compartment.oc1..your_compartment_id
OCI_ENDPOINT: https://inference.generativeai.us-chicago-1.oci.oraclecloud.com

# Oracle GenAI Model Configuration
ORACLE_GENAI_MODEL_ID: cohere.command-r-plus
ORACLE_GENAI_MAX_TOKENS: 4000
ORACLE_GENAI_TEMPERATURE: 0.1
```

#### Using Oracle GenAI Agent

The Oracle GenAI agent can be used directly:
```bash
# Query with Oracle GenAI (requires OCI configuration)
python oracle_genai_agent.py --query "your question here"

# Enable Chain of Thought with Oracle GenAI
python oracle_genai_agent.py --query "your question here" --use-cot
```

### Using CoT

You can activate the multi-agent CoT system in several ways:

1. **Command Line**:
```bash
# Using local Mistral model (default)
python local_rag_agent.py --query "your query" --use-cot

# Using OpenAI model
python rag_agent.py --query "your query" --use-cot

# Using Oracle GenAI model
python oracle_genai_agent.py --query "your query" --use-cot
```

2. **Testing the System**:
```bash
# Test with local model (default)
python tests/test_new_cot.py

# Test with OpenAI model
python tests/test_new_cot.py --model openai
```

3. **API Endpoint**:
```http
POST /query
Content-Type: application/json

{
    "query": "your query",
    "use_cot": true
}
```

### Example Output

When CoT is enabled, the system will show:
- The initial plan for answering the query
- Research findings for each step
- Reasoning process and conclusions
- Final synthesized answer
- Sources used from the knowledge base

Example:
```
Step 1: Planning
- Break down the technical components
- Identify key features
- Analyze implementation details

Step 2: Research
[Research findings for each step...]

Step 3: Reasoning
[Logical analysis and conclusions...]

Final Answer:
[Comprehensive response synthesized from all steps...]

Sources used:
- document.pdf (pages: 1, 2, 3)
- implementation.py
```

### Benefits

The multi-agent CoT approach offers several advantages:
- More structured and thorough analysis of complex queries
- Better integration with knowledge bases
- Transparent reasoning process
- Improved answer quality through specialized agents
- Works with both local and cloud-based models

## Annex: API Endpoints

### Upload PDF

```http
POST /upload/pdf
Content-Type: multipart/form-data

file: <pdf-file>
```

This endpoint uploads and processes a PDF file, storing its contents in the vector database.

### Query

```http
POST /query
Content-Type: application/json

{
    "query": "your question here",
    "use_cot": false,
    "agent_type": "local"
}
```

This endpoint processes a query through the agentic RAG pipeline and returns a response with context.

Parameters:
- `query` (required): The question to ask
- `use_cot` (optional): Enable Chain of Thought reasoning (default: false)
- `agent_type` (optional): Choose agent type - "local", "openai", or "oracle_genai" (default: "local")

### System Status

```http
GET /status
```

Returns the current system status including active vector store and available models:

```json
{
  "status": "healthy",
  "vector_store": "oracle",
  "models_available": {
    "openai": true,
    "ollama": false,
    "oracle_genai": true
  }
}
```

## Annex: Architecture

<img src="img/architecture.png" alt="Architecture" width="80%">

The system consists of several key components powered by Oracle's enterprise services:

1. **📄 Multi-Format Document Processor**: Uses `Docling` to extract and chunk text from PDF, DOCX, PPTX, HTML, images, Markdown, CSV, and more
2. **🌐 Web Processor**: Uses `Trafilatura` to extract and chunk text from websites
3. **💻 Repository Processor**: Uses `GitIngest` to extract and chunk text from code repositories
4. **🏢 Oracle Database 23ai**: High-performance vector storage and similarity search with enterprise-grade reliability
5. **🧠 Oracle GenAI Agent**: Intelligent query routing and response generation using Oracle's generative AI services
   - **Cohere Command R+**: Advanced language model for complex reasoning
   - **Multi-model support**: Access to various Oracle GenAI models
   - **Chain of Thought**: Multi-agent reasoning system
6. **🚀 FastAPI Server**: REST API endpoints for document upload, querying, and system monitoring
7. **🖥️ Gradio Interface**: User-friendly web interface with real-time Oracle service monitoring

The Oracle GenAI RAG Agent flow:

1. **Query Analysis**: Intelligently analyzes the query type and intent
2. **Multi-Collection Search**: Searches across document collections (PDF, DOCX, PPTX, HTML, images, repositories, web content)
3. **Oracle Database 23ai Retrieval**: High-performance vector similarity search using Oracle's native capabilities
4. **Context Assembly**: Combines relevant chunks from multiple sources and formats
5. **Oracle GenAI Processing**: Uses Oracle's generative AI services for contextual response generation
6. **Chain of Thought (Optional)**: Multi-agent reasoning for complex queries
7. **Response Synthesis**: Delivers comprehensive answers with source attribution

## Annex: Command Line Usage

You can run the system from the command line using Oracle GenAI:

```bash
python oracle_genai_agent.py --query "Your question here" [options]
```

### Command Line Arguments

| Argument | Description | Default |
| --- | --- | --- |
| `--query` | The query to process | *Required* |
| `--model-name` | Oracle GenAI model to use | `cohere.command-r-plus` |
| `--collection` | Collection to query (Document, Repository, Web, General) | Auto-determined |
| `--use-cot` | Enable Chain of Thought reasoning | `False` |
| `--skip-analysis` | Skip query analysis step | `False` |
| `--verbose` | Show full content of sources | `False` |
| `--quiet` | Disable verbose logging | `False` |

### Examples

Query using Oracle GenAI (default):
```bash
python oracle_genai_agent.py --query "How does vector search work?"
```

Query with Chain of Thought reasoning:
```bash
python oracle_genai_agent.py --query "Explain the difference between RAG and fine-tuning" --use-cot
```

Query a specific collection:
```bash
python oracle_genai_agent.py --query "How to implement a queue?" --collection "Repository Collection"
```

Use a specific Oracle GenAI model:
```bash
python oracle_genai_agent.py --query "Analyze this document" --model-name "meta.llama-3.1-70b-instruct"
```

## Contributing

This project is open source. Please submit your contributions by forking this repository and submitting a pull request! Oracle appreciates any contributions that are made by the open source community.

## License

Copyright (c) 2024 Oracle and/or its affiliates.

Licensed under the Universal Permissive License (UPL), Version 1.0.

See [LICENSE](../LICENSE) for more details.

ORACLE AND ITS AFFILIATES DO NOT PROVIDE ANY WARRANTY WHATSOEVER, EXPRESS OR IMPLIED, FOR ANY SOFTWARE, MATERIAL OR CONTENT OF ANY KIND CONTAINED OR PRODUCED WITHIN THIS REPOSITORY, AND IN PARTICULAR SPECIFICALLY DISCLAIM ANY AND ALL IMPLIED WARRANTIES OF TITLE, NON-INFRINGEMENT, MERCHANTABILITY, AND FITNESS FOR A PARTICULAR PURPOSE. FURTHERMORE, ORACLE AND ITS AFFILIATES DO NOT REPRESENT THAT ANY CUSTOMARY SECURITY REVIEW HAS BEEN PERFORMED WITH RESPECT TO ANY SOFTWARE, MATERIAL OR CONTENT CONTAINED OR PRODUCED WITHIN THIS REPOSITORY. IN ADDITION, AND WITHOUT LIMITING THE FOREGOING, THIRD PARTIES MAY HAVE POSTED SOFTWARE, MATERIAL OR CONTENT TO THIS REPOSITORY WITHOUT ANY REVIEW. USE AT YOUR OWN RISK.