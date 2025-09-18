"""Test structured output feature of LLMClient"""

import asyncio
from pydantic import BaseModel, Field
from typing import List
from app.workflows.clients.llm_client import LLMClient


# Define Pydantic models for structured output
class CalendarEvent(BaseModel):
    """Calendar event model matching Azure OpenAI example"""
    name: str = Field(description="Name of the event")
    date: str = Field(description="Date of the event")
    participants: List[str] = Field(description="List of participants")


class TaskPlan(BaseModel):
    """Task planning model"""
    title: str = Field(description="Title of the task")
    priority: str = Field(description="Priority level: high, medium, or low")
    steps: List[str] = Field(description="List of steps to complete the task")
    estimated_hours: float = Field(description="Estimated hours to complete")


class ProductInfo(BaseModel):
    """Product information extraction"""
    product_name: str = Field(description="Name of the product")
    price: float = Field(description="Price in dollars")
    features: List[str] = Field(description="List of key features")
    category: str = Field(description="Product category")


async def test_calendar_event():
    """Test calendar event extraction (Azure example)"""
    print("\n" + "="*60)
    print("Test 1: Calendar Event Extraction")
    print("="*60)
    
    client = LLMClient(temperature=0.7)
    
    messages = [
        {"role": "system", "content": "Extract the event information."},
        {"role": "user", "content": "Alice and Bob are going to a science fair on Friday."},
    ]
    
    try:
        event = await client.generate_structured(messages, CalendarEvent)
        print(f"✅ Successfully extracted event:")
        print(f"  Name: {event.name}")
        print(f"  Date: {event.date}")
        print(f"  Participants: {', '.join(event.participants)}")
        print(f"\nJSON output:")
        print(event.model_dump_json(indent=2))
    except Exception as e:
        print(f"❌ Failed: {e}")
    finally:
        await client.close()


async def test_task_planning():
    """Test task planning extraction"""
    print("\n" + "="*60)
    print("Test 2: Task Planning")
    print("="*60)
    
    client = LLMClient(temperature=0.7)
    
    messages = [
        {"role": "system", "content": "You are a task planning assistant. Extract task information from the user's request."},
        {"role": "user", "content": "I need to prepare a presentation for next week's board meeting about our Q4 results. This is very important."},
    ]
    
    try:
        task = await client.generate_structured(messages, TaskPlan)
        print(f"✅ Successfully created task plan:")
        print(f"  Title: {task.title}")
        print(f"  Priority: {task.priority}")
        print(f"  Estimated Hours: {task.estimated_hours}")
        print(f"  Steps:")
        for i, step in enumerate(task.steps, 1):
            print(f"    {i}. {step}")
        print(f"\nJSON output:")
        print(task.model_dump_json(indent=2))
    except Exception as e:
        print(f"❌ Failed: {e}")
    finally:
        await client.close()


async def test_product_extraction():
    """Test product information extraction"""
    print("\n" + "="*60)
    print("Test 3: Product Information Extraction")
    print("="*60)
    
    client = LLMClient(temperature=0.5)
    
    messages = [
        {"role": "system", "content": "Extract product information from the description."},
        {"role": "user", "content": "The new iPhone 15 Pro costs $999 and features a titanium design, A17 Pro chip, and advanced camera system with 5x optical zoom. It's a premium smartphone."},
    ]
    
    try:
        product = await client.generate_structured(messages, ProductInfo)
        print(f"✅ Successfully extracted product info:")
        print(f"  Product: {product.product_name}")
        print(f"  Price: ${product.price}")
        print(f"  Category: {product.category}")
        print(f"  Features:")
        for feature in product.features:
            print(f"    • {feature}")
        print(f"\nJSON output:")
        print(product.model_dump_json(indent=2))
    except Exception as e:
        print(f"❌ Failed: {e}")
    finally:
        await client.close()


async def test_with_fallback():
    """Test structured output with provider fallback"""
    print("\n" + "="*60)
    print("Test 4: Structured Output with Fallback")
    print("="*60)
    
    # Create client with fallback enabled
    client = LLMClient(
        temperature=1.0,  # This might fail on Azure o1 models
        enable_fallback=True
    )
    
    messages = [
        {"role": "system", "content": "Extract the event information."},
        {"role": "user", "content": "The team meeting is scheduled for Monday at 2 PM with John, Sarah, and Mike."},
    ]
    
    try:
        event = await client.generate_structured(messages, CalendarEvent)
        print(f"✅ Successfully extracted with fallback:")
        print(f"  Name: {event.name}")
        print(f"  Date: {event.date}")
        print(f"  Participants: {', '.join(event.participants)}")
        
        # Check which provider was used
        stats = client.stats
        print(f"\nProvider stats:")
        for provider, health in stats['provider_health'].items():
            if health['failure_count'] > 0:
                print(f"  {provider}: ⚠️ {health['failure_count']} failures")
            elif stats['requests_made'] > 0:
                print(f"  {provider}: ✅ Used successfully")
                
    except Exception as e:
        print(f"❌ Failed: {e}")
    finally:
        await client.close()


async def main():
    """Run all tests"""
    print("\n" + "🧪 Testing Structured Output Feature " + "🧪")
    
    # Run tests sequentially to avoid rate limits
    await test_calendar_event()
    await test_task_planning()
    await test_product_extraction()
    await test_with_fallback()
    
    print("\n" + "="*60)
    print("✅ All tests completed!")
    print("="*60)


if __name__ == "__main__":
    # Setup logging
    from app.core.logging import setup_development_logging
    setup_development_logging("INFO")
    
    # Run tests
    asyncio.run(main())