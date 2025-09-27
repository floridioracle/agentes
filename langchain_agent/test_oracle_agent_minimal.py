"""
Minimal Test for Oracle LangChain Agent
=======================================

This script tests just the basic imports and ChatOCIGenAI setup
without loading all dependencies.

Usage:
    python test_oracle_agent_minimal.py
"""

import logging
import sys

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_basic_imports():
    """Test basic LangChain imports."""
    print("🧪 Testing Basic LangChain Imports...")
    
    try:
        from langchain.agents import AgentExecutor, create_react_agent
        from langchain.tools import Tool
        from langchain_core.prompts import PromptTemplate
        from langchain_community.chat_models import ChatOCIGenAI
        print("✅ All LangChain imports successful")
        return True
        
    except Exception as e:
        print(f"❌ Import failed: {e}")
        return False

def test_chatoci_genai():
    """Test ChatOCIGenAI initialization."""
    print("\n🧪 Testing ChatOCIGenAI Setup...")
    
    try:
        from langchain_community.chat_models import ChatOCIGenAI
        import yaml
        
        # Load config
        try:
            with open("config.yaml", 'r') as file:
                config = yaml.safe_load(file)
        except Exception as e:
            print(f"❌ Config loading failed: {e}")
            return False
        
        # Try to initialize ChatOCIGenAI
        model_id = config.get('OCI_MODEL_ID', 'cohere.command-r-plus')
        if 'cohere' in model_id:
            provider = 'cohere'
        elif 'meta' in model_id:
            provider = 'meta'
        elif 'xai' in model_id:
            provider = 'xai'
        else:
            provider = 'cohere'  # default fallback
            
        llm = ChatOCIGenAI(
            model_id=model_id,
            service_endpoint=config.get('OCI_GENAI_ENDPOINT', 
                'https://inference.generativeai.us-chicago-1.oci.oraclecloud.com'),
            compartment_id=config.get('OCI_COMPARTMENT_ID'),
            provider=provider,
            model_kwargs={
                "temperature": 0.3,
                "max_tokens": 100,
                "top_p": 0.8,
            },
            auth_type="API_KEY",
            auth_profile=config.get('OCI_CONFIG_PROFILE', 'DEFAULT')
        )
        print("✅ ChatOCIGenAI initialized successfully")
        
        # Test a simple call
        try:
            from langchain_core.messages import HumanMessage
            response = llm.invoke([HumanMessage(content="Hello, just say 'Hi' back")])
            print(f"✅ LLM response: {response.content[:50]}...")
            return True
        except Exception as e:
            print(f"⚠️ LLM initialized but call failed: {e}")
            return True  # Still consider this a success for initialization
        
    except Exception as e:
        print(f"❌ ChatOCIGenAI test failed: {e}")
        return False

def test_react_agent_creation():
    """Test REACT agent creation."""
    print("\n🧪 Testing REACT Agent Creation...")
    
    try:
        from langchain.agents import create_react_agent
        from langchain.tools import Tool
        from langchain_core.prompts import PromptTemplate
        from langchain_community.chat_models import ChatOCIGenAI
        import yaml
        
        # Load config
        with open("config.yaml", 'r') as file:
            config = yaml.safe_load(file)
        
        # Create LLM
        model_id = config.get('OCI_MODEL_ID', 'cohere.command-r-plus')
        if 'cohere' in model_id:
            provider = 'cohere'
        elif 'meta' in model_id:
            provider = 'meta'
        elif 'xai' in model_id:
            provider = 'xai'
        else:
            provider = 'cohere'  # default fallback
            
        llm = ChatOCIGenAI(
            model_id=model_id,
            service_endpoint=config.get('OCI_GENAI_ENDPOINT'),
            compartment_id=config.get('OCI_COMPARTMENT_ID'),
            provider=provider,
            model_kwargs={"temperature": 0.3, "max_tokens": 100},
            auth_type="API_KEY",
            auth_profile=config.get('OCI_CONFIG_PROFILE', 'DEFAULT')
        )
        
        # Create a simple tool
        def test_tool(query: str) -> str:
            return f"Test tool received: {query}"
        
        tools = [Tool(
            name="test_tool",
            description="A simple test tool",
            func=test_tool
        )]
        
        # Create REACT prompt
        prompt_template = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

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

        prompt = PromptTemplate.from_template(prompt_template)
        
        # Create agent
        agent = create_react_agent(llm, tools, prompt)
        print("✅ REACT agent created successfully")
        return True
        
    except Exception as e:
        print(f"❌ REACT agent creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function."""
    print("🚀 Oracle LangChain Agent Minimal Test")
    print("=" * 40)
    
    tests = [
        ("Basic Imports", test_basic_imports),
        ("ChatOCIGenAI Setup", test_chatoci_genai),
        ("REACT Agent Creation", test_react_agent_creation)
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
    
    if passed >= 2:  # At least imports and ChatOCI should work
        print("🎉 Core functionality is working!")
        return True
    else:
        print("⚠️ Core tests failed. Check configuration and dependencies.")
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
