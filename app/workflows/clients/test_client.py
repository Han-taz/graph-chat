"""폴백 지원을 포함한 LLM 클라이언트 테스트 스크립트"""

import asyncio
import sys

from app.core.logging import setup_development_logging
from app.workflows.clients import LLMClient, LLMProvider


async def main():
    """폴백 지원을 포함한 LLM 클라이언트 테스트"""
    # Logging is already configured via centralized setup
    setup_development_logging()

    # Test with fallback enabled
    client = LLMClient(
        temperature=1.0,
        enable_fallback=True,
        circuit_breaker_threshold=2,
        circuit_breaker_timeout=30,
    )

    print("\n" + "=" * 50)
    print("LLM Client with Fallback Support Test")
    print("=" * 50)

    # Print provider configuration
    print("\nProvider Configuration:")
    stats = client.stats
    print(f"Primary Provider: {stats['primary_provider']}")
    print(f"Available Providers: {stats['available_providers']}")
    print(f"Fallback Enabled: {client.enable_fallback}")

    messages = [{"role": "user", "content": "What is 2 + 2? Answer in one word."}]

    # Test 1: Normal generation
    print("\n" + "-" * 50)
    print("Test 1: Normal Generation")
    print("-" * 50)
    try:
        response = await client.invoke(messages)
        print(f"Response: {response}")
    except Exception as e:
        print(f"Error: {e}")

    # Test 2: Streaming
    print("\n" + "-" * 50)
    print("Test 2: Streaming Generation")
    print("-" * 50)
    print("Response: ", end="", flush=True)
    try:
        async for chunk in client.stream(messages):
            print(chunk, end="", flush=True)
            sys.stdout.flush()
        print()
    except Exception as e:
        print(f"\nStreaming Error: {e}")

    # Test 3: Structured output
    print("\n" + "-" * 50)
    print("Test 3: Structured Output")
    print("-" * 50)
    try:
        from pydantic import BaseModel

        class MathAnswer(BaseModel):
            answer: int
            explanation: str

        result = await client.generate_structured(
            [{"role": "user", "content": "What is 5 + 3? Explain your answer."}],
            response_model=MathAnswer,
        )
        print(f"Structured Response: answer={result.answer}, explanation={result.explanation}")
    except Exception as e:
        print(f"Structured Output Error: {e}")

    # Test 4: Provider health status
    print("\n" + "-" * 50)
    print("Test 4: Provider Health Status")
    print("-" * 50)
    final_stats = client.stats
    print(f"Requests Made: {final_stats['requests_made']}")
    print(f"Total Tokens: {final_stats['total_tokens_processed']}")
    print("Provider Health:")
    for provider, health in final_stats["provider_health"].items():
        print(
            f"  {provider}: healthy={health['is_healthy']}, "
            f"failures={health['failure_count']}"
        )

    # Test 5: Force fallback by simulating Azure failure
    print("\n" + "-" * 50)
    print("Test 5: Simulating Primary Provider Failure")
    print("-" * 50)

    # Manually mark Azure as unhealthy to test fallback
    if LLMProvider.AZURE in client.health_monitor.provider_health:
        print("Simulating Azure OpenAI failure...")
        for i in range(3):
            client.health_monitor.record_failure(
                LLMProvider.AZURE, Exception(f"Simulated Azure failure {i+1}")
            )

    try:
        print("Attempting generation with fallback...")
        response = await client.invoke(
            [{"role": "user", "content": "Hello, how are you? Reply in 5 words."}]
        )
        print(f"Fallback Response: {response}")
    except Exception as e:
        print(f"Error even with fallback: {e}")

    # Final stats
    print("\n" + "-" * 50)
    print("Final Statistics")
    print("-" * 50)
    final_stats = client.stats
    print(f"Total Requests: {final_stats['requests_made']}")
    print("Final Provider Health:")
    for provider, health in final_stats["provider_health"].items():
        print(
            f"  {provider}: healthy={health['is_healthy']}, "
            f"failures={health['failure_count']}"
        )

    # Clean up
    await client.close()
    print("\n✅ Test completed!")


if __name__ == "__main__":
    asyncio.run(main())