"""
Simplified Oracle LangChain Agent
=================================

A simplified version of the Oracle LangChain Agent that avoids
NumPy compatibility issues by not importing heavy dependencies.

Usage:
    python oracle_langchain_agent_simple.py
"""

import os
import sys
import logging
from typing import List, Dict, Any, Optional
import yaml
from datetime import datetime

# LangChain imports
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain.memory import ConversationBufferWindowMemory
from langchain_community.chat_models import ChatOCIGenAI

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SimplifiedOracleLangchainAgent:
    """
    Simplified Oracle AI Langchain Agent that uses ChatOCIGenAI
    without heavy dependencies that cause NumPy conflicts.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the simplified Oracle LangChain agent."""
        self.config = self._load_config(config_path)
        self.llm = None
        self.agent_executor = None
        self.memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            return_messages=True,
            k=10
        )
        
        # Initialize components
        self._setup_llm()
        self._setup_agent()
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            logger.info(f"Configuration loaded from {config_path}")
            return config
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return {}
    
    def _setup_llm(self):
        """Setup Oracle GenAI LLM."""
        try:
            # Determine provider from model_id
            model_id = self.config.get('OCI_MODEL_ID', '"meta.llama-4-maverick-17b-128e-instruct-fp8')           
            self.llm = ChatOCIGenAI(
                model_id=model_id,
                service_endpoint=self.config.get('OCI_GENAI_ENDPOINT', 
                    'https://inference.generativeai.us-chicago-1.oci.oraclecloud.com'),
                compartment_id=self.config.get('OCI_COMPARTMENT_ID'),
                provider=self.config.get('PROVIDER', 
                    'meta'),
                model_kwargs={
                    "temperature": 0.3,
                    "max_tokens": 1000,
                    "top_p": 0.8,
                    "frequency_penalty": 0,
                    "presence_penalty": 0,
                },
                auth_type="API_KEY",
                auth_profile=self.config.get('OCI_CONFIG_PROFILE', 'DEFAULT')
            )
            logger.info("✅ Oracle GenAI LLM (ChatOCIGenAI) initialized")
            
        except Exception as e:
            logger.error(f"❌ Failed to setup LLM: {e}")
            raise
    
    def _create_tools(self) -> List[Tool]:
        """Create simple tools for the agent."""
        tools = []
        
        # Simple echo tool
        def echo_tool(text: str) -> str:
            """Echo the input text."""
            return f"Echo: {text}"
        
        tools.append(Tool(
            name="echo",
            description="Echo back the input text",
            func=echo_tool
        ))
        
        # Simple calculator tool
        def calculator_tool(expression: str) -> str:
            """Simple calculator for basic math."""
            try:
                # Only allow safe mathematical expressions
                allowed_chars = set('0123456789+-*/().')
                if not all(c in allowed_chars or c.isspace() for c in expression):
                    return "Error: Only basic math operations allowed"
                
                result = eval(expression)
                return f"Result: {result}"
            except Exception as e:
                return f"Error: {e}"
        
        tools.append(Tool(
            name="calculator",
            description="Calculate basic mathematical expressions (e.g., '2+2', '10*5')",
            func=calculator_tool
        ))
        
        # Information tool
        def info_tool(query: str) -> str:
            """Provide information about Oracle technologies."""
            oracle_info = {
                "database": "Oracle Database is a multi-model database management system produced by Oracle Corporation.",
                "genai": "Oracle GenAI is a fully managed service that provides access to large language models.",
                "cloud": "Oracle Cloud Infrastructure (OCI) is a cloud computing service offered by Oracle Corporation.",
                "langchain": "LangChain is a framework for developing applications powered by language models.",
                "vector": "Vector databases store and search high-dimensional vectors for AI applications."
            }
            
            query_lower = query.lower()
            for key, info in oracle_info.items():
                if key in query_lower:
                    return info
            
            return "I can provide information about Oracle Database, GenAI, Cloud, LangChain, and Vector technologies."
        
        tools.append(Tool(
            name="oracle_info",
            description="Get information about Oracle technologies and services",
            func=info_tool
        ))
        
        return tools
    
    def _setup_agent(self):
        """Setup the LangChain REACT agent."""
        try:
            tools = self._create_tools()
            
            # Create REACT prompt template
            react_prompt_template = """You are an Oracle AI assistant powered by Oracle GenAI services.
You can help users with questions about Oracle technologies and perform simple tasks.

Available tools:
{tools}

Use EXACTLY this format:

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

            prompt = PromptTemplate.from_template(react_prompt_template)
            
            # Create REACT agent
            agent = create_react_agent(
                llm=self.llm,
                tools=tools,
                prompt=prompt
            )
            
            # Create agent executor
            self.agent_executor = AgentExecutor(
                agent=agent,
                tools=tools,
                verbose=True,
                max_iterations=5,
                stream_runnable=False,
                handle_parsing_errors=True
            )
            
            logger.info("✅ Simplified LangChain REACT agent initialized")
            
        except Exception as e:
            logger.error(f"❌ Failed to setup agent: {e}")
            raise
    
    def chat(self, message: str) -> str:
        """Chat with the agent."""
        try:
            # Add message to memory
            self.memory.chat_memory.add_user_message(message)
            
            # Invoke agent
            response = self.agent_executor.invoke({
                "input": message
            })
            
            # Extract output
            output = response.get("output", "No response generated")
            
            # Add response to memory
            self.memory.chat_memory.add_ai_message(output)
            
            return output
            
        except Exception as e:
            logger.error(f"Error in chat: {e}")
            error_msg = f"I encountered an error: {e}"
            self.memory.chat_memory.add_ai_message(error_msg)
            return error_msg
    
    def get_conversation_history(self) -> List[Dict[str, str]]:
        """Get the conversation history."""
        history = []
        for message in self.memory.chat_memory.messages:
            if isinstance(message, HumanMessage):
                history.append({"role": "user", "content": message.content})
            elif isinstance(message, AIMessage):
                history.append({"role": "assistant", "content": message.content})
        return history
    
    def clear_conversation_history(self):
        """Clear the conversation history."""
        self.memory.clear()
        logger.info("Conversation history cleared")


def main():
    """Main function for testing the simplified agent."""
    try:
        print("🤖 Simplified Oracle AI Langchain Agent")
        print("=" * 45)
        
        # Initialize agent
        agent = SimplifiedOracleLangchainAgent()
        print("✅ Agent initialized successfully!")
        
        print("\nType 'quit' to exit, 'clear' to clear history, or ask any question.")
        print("Available commands:")
        print("- Ask about Oracle technologies")
        print("- Use the calculator (e.g., 'calculate 2+2')")
        print("- Echo text back")
        
        while True:
            user_input = input("\n👤 You: ").strip()
            
            if user_input.lower() == 'quit':
                break
            elif user_input.lower() == 'clear':
                agent.clear_conversation_history()
                print("🧹 Conversation history cleared!")
                continue
            
            if user_input:
                print("\n🤖 Agent: ", end="")
                response = agent.chat(user_input)
                print(response)
        
        print("\n👋 Goodbye!")
        
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
