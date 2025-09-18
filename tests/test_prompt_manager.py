"""
Tests for the PromptManager class

Tests cover loading, caching, versioning, and integration features.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, AsyncMock, patch
import yaml

from app.workflows.prompts.manager import (
    PromptManager,
    PromptType,
    PromptTemplate,
    PromptMetadata,
    get_prompt_manager
)


@pytest.fixture
def temp_prompt_dir():
    """Create a temporary directory with test prompts"""
    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir)
    
    # Create directory structure
    (temp_path / "system").mkdir(parents=True)
    (temp_path / "user").mkdir(parents=True)
    
    # Create test prompt files
    
    # System prompt (text file)
    system_prompt = temp_path / "system" / "test_system.txt"
    system_prompt.write_text(
        "You are a test assistant.\nContext: {context}\nMode: {mode}"
    )
    
    # User prompt (text file)
    user_prompt = temp_path / "user" / "test_user.txt"
    user_prompt.write_text("User query: {query}")
    
    # YAML prompt
    yaml_prompt = temp_path / "system" / "yaml_prompt.yaml"
    yaml_data = {
        "name": "yaml_test",
        "version": "1.0",
        "type": "system",
        "description": "Test YAML prompt",
        "template": "This is a YAML template with {variable}",
        "variables": ["variable"],
        "tags": ["test", "yaml"],
        "default_values": {"variable": "default_value"}
    }
    with open(yaml_prompt, 'w') as f:
        yaml.dump(yaml_data, f)
    
    # Versioned prompt
    versioned_prompt = temp_path / "user" / "versioned.yaml"
    versioned_data = {
        "name": "versioned_prompt",
        "version": "2.0",
        "type": "user",
        "template": "Version 2.0: {content}",
        "variables": ["content"]
    }
    with open(versioned_prompt, 'w') as f:
        yaml.dump(versioned_data, f)
    
    yield temp_path
    
    # Cleanup
    shutil.rmtree(temp_dir)


@pytest.fixture
def prompt_manager(temp_prompt_dir):
    """Create a PromptManager instance with test prompts"""
    return PromptManager(
        base_dir=temp_prompt_dir,
        cache_enabled=True,
        auto_reload=False,
        validate_on_load=True
    )


class TestPromptManager:
    """Test suite for PromptManager"""
    
    def test_initialization(self, prompt_manager, temp_prompt_dir):
        """Test PromptManager initialization"""
        assert prompt_manager.base_dir == temp_prompt_dir
        assert prompt_manager.cache_enabled is True
        assert prompt_manager.auto_reload is False
        assert len(prompt_manager._prompt_cache) > 0
    
    def test_load_text_prompt(self, prompt_manager):
        """Test loading text file prompts"""
        # Get text prompt
        template = prompt_manager.get_template("test_system")
        
        assert template.metadata.name == "test_system"
        assert template.metadata.type == PromptType.SYSTEM
        assert "context" in template.metadata.variables
        assert "mode" in template.metadata.variables
    
    def test_load_yaml_prompt(self, prompt_manager):
        """Test loading YAML file prompts"""
        # Get YAML prompt
        template = prompt_manager.get_template("yaml_test")
        
        assert template.metadata.name == "yaml_test"
        assert template.metadata.version == "1.0"
        assert template.metadata.type == PromptType.SYSTEM
        assert template.metadata.description == "Test YAML prompt"
        assert "test" in template.metadata.tags
        assert template.default_values == {"variable": "default_value"}
    
    def test_get_prompt_with_variables(self, prompt_manager):
        """Test getting formatted prompts with variables"""
        # Test with all variables provided
        prompt = prompt_manager.get_prompt(
            "test_system",
            variables={"context": "test context", "mode": "testing"}
        )
        assert "You are a test assistant." in prompt
        assert "Context: test context" in prompt
        assert "Mode: testing" in prompt
        
        # Test with kwargs
        prompt = prompt_manager.get_prompt(
            "test_user",
            query="What is Python?"
        )
        assert "User query: What is Python?" in prompt
    
    def test_missing_variables_error(self, prompt_manager):
        """Test error handling for missing variables"""
        with pytest.raises(ValueError) as exc_info:
            prompt_manager.get_prompt(
                "test_system",
                variables={"context": "test"}  # Missing 'mode'
            )
        assert "Missing required variables" in str(exc_info.value)
    
    def test_default_values(self, prompt_manager):
        """Test default values in YAML prompts"""
        # Should use default value
        prompt = prompt_manager.get_prompt("yaml_test")
        assert "This is a YAML template with default_value" in prompt
        
        # Should override default value
        prompt = prompt_manager.get_prompt(
            "yaml_test",
            variable="custom_value"
        )
        assert "This is a YAML template with custom_value" in prompt
    
    def test_prompt_versioning(self, prompt_manager):
        """Test prompt versioning"""
        # Get specific version
        template = prompt_manager.get_template("versioned_prompt", version="2.0")
        assert template.metadata.version == "2.0"
        
        # Format versioned prompt
        prompt = prompt_manager.get_prompt(
            "versioned_prompt",
            version="2.0",
            content="test content"
        )
        assert "Version 2.0: test content" in prompt
    
    def test_list_prompts(self, prompt_manager):
        """Test listing prompts"""
        # List all prompts
        all_prompts = prompt_manager.list_prompts()
        assert len(all_prompts) > 0
        
        # List by type
        system_prompts = prompt_manager.list_prompts(prompt_type=PromptType.SYSTEM)
        user_prompts = prompt_manager.list_prompts(prompt_type=PromptType.USER)
        
        assert all(p['type'] == 'system' for p in system_prompts)
        assert all(p['type'] == 'user' for p in user_prompts)
    
    def test_create_chat_messages(self, prompt_manager):
        """Test creating chat messages"""
        messages = prompt_manager.create_chat_messages(
            system_template="test_system",
            system_variables={"context": "chat context", "mode": "chat"},
            user_template="test_user",
            user_variables={"query": "Hello"}
        )
        
        assert len(messages) == 2
        assert messages[0]['role'] == 'system'
        assert "chat context" in messages[0]['content']
        assert messages[1]['role'] == 'user'
        assert "User query: Hello" in messages[1]['content']
    
    def test_create_chat_messages_with_history(self, prompt_manager):
        """Test creating chat messages with history"""
        history = [
            {"role": "user", "content": "Previous question"},
            {"role": "assistant", "content": "Previous answer"}
        ]
        
        messages = prompt_manager.create_chat_messages(
            system_prompt="System prompt",
            user_prompt="New question",
            history=history
        )
        
        assert len(messages) == 4
        assert messages[0]['role'] == 'system'
        assert messages[1] == history[0]
        assert messages[2] == history[1]
        assert messages[3]['content'] == "New question"
    
    def test_few_shot_prompt(self, prompt_manager):
        """Test few-shot prompt creation"""
        examples = [
            {"input": "2+2", "output": "4"},
            {"input": "3+3", "output": "6"}
        ]
        
        few_shot = prompt_manager.create_few_shot_prompt(
            template_name="test_user",
            examples=examples,
            query="5+5",
            query="5+5"  # This will be used in the template
        )
        
        assert "Example 1:" in few_shot
        assert "Input: 2+2" in few_shot
        assert "Output: 4" in few_shot
        assert "Input: 5+5" in few_shot
    
    def test_save_prompt(self, prompt_manager, temp_prompt_dir):
        """Test saving a new prompt"""
        file_path = prompt_manager.save_prompt(
            name="new_prompt",
            template="This is a new prompt with {param}",
            prompt_type=PromptType.USER,
            version="1.0",
            description="Test saving prompt",
            tags=["test", "new"],
            overwrite=True
        )
        
        assert file_path.exists()
        assert file_path.parent == temp_prompt_dir / "user"
        
        # Verify it can be loaded
        prompt = prompt_manager.get_prompt("new_prompt", param="value")
        assert "This is a new prompt with value" in prompt
    
    def test_reload_prompts(self, prompt_manager, temp_prompt_dir):
        """Test reloading prompts from disk"""
        initial_count = len(prompt_manager._prompt_cache)
        
        # Add a new file directly to disk
        new_file = temp_prompt_dir / "user" / "dynamic.txt"
        new_file.write_text("Dynamic prompt: {content}")
        
        # Reload
        prompt_manager.reload_prompts()
        
        # Check that new prompt is loaded
        prompt = prompt_manager.get_prompt("dynamic", content="test")
        assert "Dynamic prompt: test" in prompt
    
    def test_get_stats(self, prompt_manager):
        """Test getting statistics"""
        stats = prompt_manager.get_stats()
        
        assert 'total_prompts' in stats
        assert 'prompts_by_type' in stats
        assert 'cache_enabled' in stats
        assert stats['cache_enabled'] is True
        assert stats['total_prompts'] > 0
    
    def test_prompt_not_found_error(self, prompt_manager):
        """Test error when prompt not found"""
        with pytest.raises(ValueError) as exc_info:
            prompt_manager.get_prompt("non_existent_prompt")
        assert "Prompt not found" in str(exc_info.value)
    
    def test_singleton_manager(self, temp_prompt_dir):
        """Test singleton pattern for get_prompt_manager"""
        manager1 = get_prompt_manager(base_dir=temp_prompt_dir)
        manager2 = get_prompt_manager()  # Should return same instance
        
        assert manager1 is manager2


@pytest.mark.asyncio
class TestLLMIntegration:
    """Test LLM client integration"""
    
    async def test_generate_with_llm(self, prompt_manager):
        """Test generating with LLM client"""
        # Mock LLM client
        mock_client = AsyncMock()
        mock_client.generate.return_value = "Generated response"
        
        response = await prompt_manager.generate_with_llm(
            mock_client,
            prompt_name="test_user",
            variables={"query": "Test query"},
            system_prompt_name="test_system",
            system_variables={"context": "test", "mode": "test"}
        )
        
        assert response == "Generated response"
        mock_client.generate.assert_called_once()
        
        # Check the messages passed to LLM
        call_args = mock_client.generate.call_args[0][0]
        assert len(call_args) == 2
        assert call_args[0]['role'] == 'system'
        assert call_args[1]['role'] == 'user'
    
    async def test_stream_with_llm(self, prompt_manager):
        """Test streaming with LLM client"""
        # Mock LLM client with streaming
        mock_client = AsyncMock()
        
        async def mock_stream(*args, **kwargs):
            for chunk in ["Hello", " ", "world"]:
                yield chunk
        
        mock_client.stream = mock_stream
        
        chunks = []
        async for chunk in prompt_manager.stream_with_llm(
            mock_client,
            prompt_name="test_user",
            variables={"query": "Test"},
            system_prompt_name="test_system",
            system_variables={"context": "test", "mode": "stream"}
        ):
            chunks.append(chunk)
        
        assert chunks == ["Hello", " ", "world"]


@pytest.mark.parametrize("prompt_type,expected_dir", [
    (PromptType.SYSTEM, "system"),
    (PromptType.USER, "user"),
    (PromptType.ASSISTANT, "assistant"),
])
def test_prompt_type_directory_mapping(temp_prompt_dir, prompt_type, expected_dir):
    """Test that prompts are saved to correct directories based on type"""
    manager = PromptManager(base_dir=temp_prompt_dir)
    
    file_path = manager.save_prompt(
        name=f"test_{prompt_type.value}",
        template=f"Test {prompt_type.value} prompt",
        prompt_type=prompt_type,
        overwrite=True
    )
    
    assert file_path.parent.name == expected_dir


def test_auto_variable_detection(temp_prompt_dir):
    """Test automatic variable detection from template"""
    manager = PromptManager(base_dir=temp_prompt_dir)
    
    file_path = manager.save_prompt(
        name="auto_vars",
        template="Hello {name}, your age is {age} and location is {location}",
        prompt_type=PromptType.USER,
        # Don't specify variables - should auto-detect
        overwrite=True
    )
    
    template = manager.get_template("auto_vars")
    assert set(template.metadata.variables) == {"name", "age", "location"}