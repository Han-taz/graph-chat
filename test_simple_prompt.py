"""Test simple prompt manager"""

import asyncio
from app.workflows.prompts.simple_manager import get_prompt_manager
from app.workflows.clients.llm_client import LLMClient


async def main():
    # Get the prompt manager
    manager = get_prompt_manager()
    
    print("Available prompts:", manager.list_prompts())
    print()
    
    # Get a system prompt
    system_prompt = manager.get_prompt("base", context="You are a helpful assistant")
    print("System Prompt:")
    print(system_prompt)
    print()
    
    # Get a user prompt
    user_prompt = manager.get_prompt("query", query="What is Python?")
    print("User Prompt:")
    print(user_prompt)
    print()
    
    # Create messages for LLM
    messages = manager.create_messages(
        system_prompt="base",
        user_prompt="query",
        system_kwargs={"context": "Python programming expert"},
        user_kwargs={"query": "Explain list comprehensions"}
    )
    print("Messages for LLM:")
    for msg in messages:
        print(f"- {msg['role']}: {msg['content'][:100]}...")
    print()
    
    # Use with LLM client
    client = LLMClient(temperature=1.0)
    
    # Simple generation
    response = await client.generate(messages)
    print("LLM Response:")
    print(response)
    
    await client.close()


if __name__ == "__main__":
    asyncio.run(main())