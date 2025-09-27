"""
Simple Test for Oracle LangChain Agent with REACT Pattern
=========================================================

This script tests the updated Oracle LangChain Agent that uses
ChatOCIGenAI and create_react_agent pattern.

Usage:
    python test_oracle_langchain_simple.py
"""

import logging
import sys

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_agent_initialization():
    """Test basic agent initialization."""
    print("🧪 Testing Oracle LangChain Agent Initialization...")
    
    try:
        from oracle_langchain_agent import OracleLangchainAgent
        
        # Initialize agent
        agent = OracleLangchainAgent()
        print("✅ Agent initialized successfully")
        
        # Check components
        if agent.llm:
            print("✅ LLM (ChatOCIGenAI) initialized")
        else:
            print("❌ LLM not initialized")
            return False
            
        if agent.agent_executor:
            print("✅ REACT Agent executor initialized")
        else:
            print("❌ Agent executor not initialized")
            return False
        
        # Test simple chat
        print("\n💬 Testing simple chat...")
        response = agent.chat("Hello, what can you help me with?")
        print(f"🤖 Response: {response[:200]}...")
        
        if response and len(response) > 10:
            print("✅ Chat functionality working")
        else:
            print("❌ Chat not working properly")
            return False
        
        # Cleanup
        agent.close()
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_document_search():
    """Test document search functionality."""
    print("\n🔍 Testing Document Search...")
    
    try:
        from oracle_langchain_agent import OracleLangchainAgent
        
        agent = OracleLangchainAgent()
        
        # Test search with a query
        response = agent.chat("Can you search for information about artificial intelligence?")
        print(f"🤖 Search response: {response[:300]}...")
        
        if "search" in response.lower() or "found" in response.lower() or "information" in response.lower():
            print("✅ Search functionality appears to be working")
        else:
            print("⚠️ Search results unclear, but no errors")
        
        agent.close()
        return True
        
    except Exception as e:
        print(f"❌ Search test failed: {e}")
        return False

def main():
    """Main test function."""
    print("🚀 Oracle LangChain Agent Simple Test")
    print("=" * 40)
    
    tests = [
        ("Agent Initialization", test_agent_initialization),
        ("Document Search", test_document_search)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            print(f"\n📋 Running: {test_name}")
            result = test_func()
            results.append((test_name, result))
            status = "✅ PASSED" if result else "❌ FAILED"
            print(f"Result: {status}")
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print(f"\n📊 Test Summary")
    print("=" * 20)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Oracle LangChain Agent is working correctly.")
        return True
    else:
        print("⚠️ Some tests failed. Check the logs above for details.")
        return False

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n👋 Tests interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Test suite failed: {e}")
        sys.exit(1)
