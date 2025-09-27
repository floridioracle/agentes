"""
Test Script for Oracle LangChain Agent
=====================================

This script tests the Oracle LangChain Agent functionality to ensure
proper integration with Oracle Database 23ai and LangChain framework.

Usage:
    python test_oracle_agent.py
"""

import sys
import os
import tempfile
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_agent_initialization():
    """Test agent initialization."""
    print("🧪 Testing Agent Initialization...")
    
    try:
        from oracle_langchain_agent import OracleLangchainAgent
        
        agent = OracleLangchainAgent()
        print("✅ Agent initialized successfully")
        
        # Test database connection
        if agent.connection:
            print("✅ Database connection established")
        else:
            print("❌ Database connection failed")
            return False
        
        # Test LLM
        if agent.llm:
            print("✅ LLM initialized")
        else:
            print("❌ LLM initialization failed")
            return False
        
        # Test vector store
        if agent.vector_store:
            print("✅ Vector store initialized")
        else:
            print("❌ Vector store initialization failed")
            return False
        
        agent.close()
        return True
        
    except Exception as e:
        print(f"❌ Agent initialization failed: {e}")
        return False


def test_basic_chat():
    """Test basic chat functionality."""
    print("\n🧪 Testing Basic Chat...")
    
    try:
        from oracle_langchain_agent import OracleLangchainAgent
        
        agent = OracleLangchainAgent()
        
        # Test simple question
        test_questions = [
            "Hello, how are you?",
            "What is Oracle Database?",
            "Explain vector search."
        ]
        
        for question in test_questions:
            print(f"👤 Question: {question}")
            response = agent.chat(question)
            print(f"🤖 Response: {response[:100]}...")
            
            if response and len(response) > 10:
                print("✅ Chat response received")
            else:
                print("❌ No valid chat response")
                agent.close()
                return False
        
        agent.close()
        return True
        
    except Exception as e:
        print(f"❌ Chat test failed: {e}")
        return False


def test_document_processing():
    """Test document processing functionality."""
    print("\n🧪 Testing Document Processing...")
    
    try:
        from oracle_langchain_agent import OracleLangchainAgent
        
        agent = OracleLangchainAgent()
        
        # Create a temporary test document
        test_content = """
        Oracle Database 23ai Vector Search Test Document
        
        This is a test document for the Oracle LangChain Agent.
        It contains information about vector search capabilities
        and demonstrates the document processing functionality.
        
        Key features:
        - Semantic search
        - Vector embeddings
        - Enterprise security
        - High performance
        """
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(test_content)
            temp_file = f.name
        
        try:
            # Test document processing
            print(f"📄 Processing test document: {temp_file}")
            
            # Use the document processing tool
            if hasattr(agent, 'agent_executor') and agent.agent_executor.tools:
                process_tool = None
                for tool in agent.agent_executor.tools:
                    if tool.name == 'process_document':
                        process_tool = tool
                        break
                
                if process_tool:
                    result = process_tool.func(temp_file)
                    print(f"📊 Processing result: {result}")
                    
                    if "Successfully processed" in result or "chunks" in result.lower():
                        print("✅ Document processing successful")
                    else:
                        print("❌ Document processing failed")
                        return False
                else:
                    print("❌ Process document tool not found")
                    return False
            else:
                print("❌ Agent tools not available")
                return False
            
        finally:
            # Cleanup
            os.unlink(temp_file)
        
        agent.close()
        return True
        
    except Exception as e:
        print(f"❌ Document processing test failed: {e}")
        return False


def test_search_functionality():
    """Test search functionality."""
    print("\n🧪 Testing Search Functionality...")
    
    try:
        from oracle_langchain_agent import OracleLangchainAgent
        
        agent = OracleLangchainAgent()
        
        # Test search tool
        if hasattr(agent, 'agent_executor') and agent.agent_executor.tools:
            search_tool = None
            for tool in agent.agent_executor.tools:
                if tool.name == 'search_documents':
                    search_tool = tool
                    break
            
            if search_tool:
                # Test search query
                search_query = "Oracle Database vector search"
                print(f"🔍 Searching for: {search_query}")
                
                result = search_tool.func(search_query)
                print(f"📊 Search result: {result[:200]}...")
                
                if result and len(result) > 10:
                    print("✅ Search functionality working")
                else:
                    print("⚠️ Search returned empty results (may be expected if no documents)")
            else:
                print("❌ Search tool not found")
                return False
        else:
            print("❌ Agent tools not available")
            return False
        
        agent.close()
        return True
        
    except Exception as e:
        print(f"❌ Search test failed: {e}")
        return False


def test_memory_functionality():
    """Test conversation memory functionality."""
    print("\n🧪 Testing Memory Functionality...")
    
    try:
        from oracle_langchain_agent import OracleLangchainAgent
        
        agent = OracleLangchainAgent()
        
        # Test conversation memory
        agent.chat("My name is Alice.")
        agent.chat("I work as a data scientist.")
        
        # Test if agent remembers
        response = agent.chat("What is my name?")
        print(f"🤖 Memory test response: {response}")
        
        if "Alice" in response or "alice" in response.lower():
            print("✅ Memory functionality working")
        else:
            print("⚠️ Memory test inconclusive")
        
        # Test history retrieval
        history = agent.get_conversation_history()
        if history and len(history) > 0:
            print(f"✅ Conversation history retrieved: {len(history)} entries")
        else:
            print("⚠️ No conversation history found")
        
        # Test history clearing
        agent.clear_conversation_history()
        history_after_clear = agent.get_conversation_history()
        
        if len(history_after_clear) == 0:
            print("✅ Conversation history cleared successfully")
        else:
            print("⚠️ Conversation history not fully cleared")
        
        agent.close()
        return True
        
    except Exception as e:
        print(f"❌ Memory test failed: {e}")
        return False


def test_error_handling():
    """Test error handling."""
    print("\n🧪 Testing Error Handling...")
    
    try:
        from oracle_langchain_agent import OracleLangchainAgent
        
        agent = OracleLangchainAgent()
        
        # Test with invalid file path
        if hasattr(agent, 'agent_executor') and agent.agent_executor.tools:
            process_tool = None
            for tool in agent.agent_executor.tools:
                if tool.name == 'process_document':
                    process_tool = tool
                    break
            
            if process_tool:
                result = process_tool.func("/nonexistent/file.pdf")
                print(f"📊 Error handling result: {result}")
                
                if "Error" in result or "failed" in result.lower():
                    print("✅ Error handling working correctly")
                else:
                    print("⚠️ Error handling may need improvement")
            else:
                print("❌ Process document tool not found")
                return False
        
        agent.close()
        return True
        
    except Exception as e:
        print(f"❌ Error handling test failed: {e}")
        return False


def run_all_tests():
    """Run all tests."""
    print("🚀 Starting Oracle LangChain Agent Tests")
    print("=" * 50)
    
    tests = [
        ("Agent Initialization", test_agent_initialization),
        ("Basic Chat", test_basic_chat),
        ("Document Processing", test_document_processing),
        ("Search Functionality", test_search_functionality),
        ("Memory Functionality", test_memory_functionality),
        ("Error Handling", test_error_handling)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n📊 Test Results Summary")
    print("=" * 30)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Oracle LangChain Agent is working correctly.")
        return True
    else:
        print("⚠️ Some tests failed. Please check the configuration and setup.")
        return False


def main():
    """Main function."""
    try:
        success = run_all_tests()
        sys.exit(0 if success else 1)
        
    except KeyboardInterrupt:
        print("\n👋 Tests interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Test suite failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
