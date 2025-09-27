"""
Demo Script for Oracle LangChain Agent
======================================

This script demonstrates the Oracle LangChain Agent functionality
with automated test queries.

Usage:
    python demo_oracle_agent.py
"""

from oracle_langchain_agent_simple import SimplifiedOracleLangchainAgent
import time

def demo_oracle_agent():
    """Demonstrate the Oracle LangChain Agent."""
    print("🚀 Oracle LangChain Agent Demo")
    print("=" * 40)
    
    try:
        # Initialize agent
        print("Initializing Oracle LangChain Agent...")
        agent = SimplifiedOracleLangchainAgent()
        print("✅ Agent initialized successfully!\n")
        
        # Test queries
        test_queries = [
            "What is Oracle GenAI?",
            "Calculate 15 * 7 + 3",
            "Echo: Hello from Oracle AI!",
            "Tell me about Oracle Database",
            "What can you help me with?"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"📋 Test {i}: {query}")
            print("🤖 Agent Response:")
            
            try:
                response = agent.chat(query)
                print(f"{response}\n")
                print("-" * 50)
                
                # Small delay between queries
                time.sleep(1)
                
            except Exception as e:
                print(f"❌ Error: {e}\n")
                print("-" * 50)
        
        # Show conversation history
        print("\n📚 Conversation History:")
        history = agent.get_conversation_history()
        for entry in history[-4:]:  # Show last 4 entries
            role = "👤 User" if entry["role"] == "user" else "🤖 Assistant"
            content = entry["content"][:100] + "..." if len(entry["content"]) > 100 else entry["content"]
            print(f"{role}: {content}")
        
        print(f"\n✅ Demo completed! Total exchanges: {len(history)//2}")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    demo_oracle_agent()
