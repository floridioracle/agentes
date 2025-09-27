# New Architecture Diagram Specification

## Agentic RAG System - Oracle-Powered Multi-Format Architecture

### Overview
This document describes the new architecture for the Agentic RAG system, emphasizing Oracle Database 23ai, Oracle GenAI services, and multi-format document processing capabilities.

### Architecture Components

#### 1. Input Layer (Top)
**Multi-Format Document Sources:**
- 📄 **PDF Documents** (.pdf)
- 📊 **Microsoft Office** (.docx, .pptx)
- 🌐 **Web Documents** (.html, .htm)
- 🖼️ **Images** (.png, .jpg, .jpeg, .gif, .bmp, .tiff, .webp)
- 📝 **Markdown** (.md, .markdown)
- 📋 **AsciiDoc** (.adoc)
- 📈 **Data Files** (.csv)
- 🔗 **Web URLs** (live content)
- 💻 **Code Repositories** (GitHub, local)

#### 2. Processing Layer (Middle-Top)
**Document Processors:**
- 🔄 **DocumentProcessor** (Docling-powered)
  - Multi-format support
  - Intelligent chunking
  - Metadata extraction
- 🌐 **WebProcessor** (Trafilatura)
- 💻 **RepoProcessor** (GitIngest)

#### 3. Storage Layer (Middle)
**Oracle Database 23ai Vector Store:**
- 🏢 **Primary Vector Storage**
- ⚡ **High-Performance Search**
- 🔒 **Enterprise Security**
- 📊 **Real-time Monitoring**
- 🔄 **Automatic Failover** (ChromaDB backup)

**Collections:**
- 📄 Document Collection (PDF, DOCX, PPTX, HTML, images, etc.)
- 💻 Repository Collection (code and documentation)
- 🌐 Web Knowledge Base (web content)
- 🧠 General Knowledge (model knowledge)

#### 4. AI Processing Layer (Middle-Bottom)
**Oracle GenAI Services:**
- 🧠 **Cohere Command R+** (primary model)
- 🤖 **Meta Llama 3.1 70B** (alternative)
- 🔗 **Multi-Agent Chain of Thought**
  - Planner Agent
  - Research Agent
  - Reasoning Agent
  - Synthesis Agent

#### 5. Application Layer (Bottom)
**Interfaces:**
- 🚀 **FastAPI REST API**
  - Document upload endpoints
  - Query processing
  - Status monitoring
- 🖥️ **Gradio Web Interface**
  - Multi-format document upload
  - Real-time chat
  - Oracle service monitoring
  - Chain of Thought visualization

### Data Flow

1. **Document Ingestion:**
   ```
   Multi-Format Documents → DocumentProcessor → Chunks → Oracle DB 23ai
   ```

2. **Query Processing:**
   ```
   User Query → Oracle GenAI Agent → Oracle DB 23ai Search → Context Assembly → Oracle GenAI Response
   ```

3. **Chain of Thought Flow:**
   ```
   Complex Query → Planner → Research → Reasoning → Synthesis → Final Answer
   ```

### Key Differentiators

1. **🏢 Enterprise Oracle Integration**
   - Oracle Database 23ai for vector storage
   - Oracle GenAI for intelligent responses
   - Enterprise-grade security and reliability

2. **📄 Comprehensive Format Support**
   - Beyond PDF: DOCX, PPTX, HTML, images, Markdown, CSV
   - Unified processing pipeline
   - Format-specific optimizations

3. **🧠 Advanced AI Reasoning**
   - Multi-agent Chain of Thought
   - Intelligent query routing
   - Context-aware responses

4. **🎯 High Availability**
   - Automatic failover mechanisms
   - Real-time health monitoring
   - Resilient architecture

### Visual Layout Suggestions

**Top Section:** Input sources arranged in a grid showing different document types and formats
**Middle-Top:** Processing components with arrows showing data flow
**Middle:** Oracle Database 23ai as the central hub with collection icons
**Middle-Bottom:** Oracle GenAI services with model options
**Bottom:** Application interfaces (API and Web UI)

**Color Scheme:**
- Oracle Red (#FF0000) for Oracle services
- Blue (#0066CC) for document processing
- Green (#00AA00) for successful operations
- Orange (#FF8800) for monitoring and status

**Icons:**
- Use Oracle branding for Oracle services
- Document type icons for different formats
- Flow arrows to show data movement
- Status indicators for health monitoring
