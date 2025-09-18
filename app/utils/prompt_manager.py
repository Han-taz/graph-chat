"""Prompt Manager Utility"""

from pathlib import Path
from typing import Any


class PromptManager:
    """Manager for handling prompt templates"""

    def __init__(self, templates_dir: Path | None = None):
        """
        Initialize prompt manager

        Args:
            templates_dir: Directory containing prompt templates
        """
        self.templates_dir = templates_dir or Path("app/workflows/prompts/templates")
        self._cache: dict[str, str] = {}

    def load_template(self, template_name: str, category: str = "system") -> str:
        """
        Load a prompt template

        Args:
            template_name: Name of the template file (without extension)
            category: Category folder (system, user, etc.)

        Returns:
            Template content
        """
        cache_key = f"{category}/{template_name}"

        if cache_key in self._cache:
            return self._cache[cache_key]

        template_path = self.templates_dir / category / f"{template_name}.txt"

        if not template_path.exists():
            raise FileNotFoundError(f"Template not found: {template_path}")

        with template_path.open(encoding="utf-8") as f:
            content = f.read()

        self._cache[cache_key] = content
        return content

    def format_template(
        self, template_name: str, category: str = "system", **kwargs: Any
    ) -> str:
        """
        Load and format a template with variables

        Args:
            template_name: Name of the template
            category: Category folder
            **kwargs: Variables to format in the template

        Returns:
            Formatted template
        """
        template = self.load_template(template_name, category)

        try:
            return template.format(**kwargs)
        except KeyError as e:
            raise ValueError(f"Missing required template variable: {e}") from e

    def create_chat_prompt(
        self, system_template: str, user_message: str, **system_vars: Any
    ) -> list:
        """
        Create a chat prompt with system and user messages

        Args:
            system_template: Name of system template
            user_message: User message content
            **system_vars: Variables for system template

        Returns:
            List of message dictionaries
        """
        system_content = self.format_template(
            system_template, category="system", **system_vars
        )

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_message},
        ]

    def save_template(self, template_name: str, content: str, category: str = "system"):
        """
        Save a new template

        Args:
            template_name: Name for the template
            content: Template content
            category: Category folder
        """
        template_path = self.templates_dir / category / f"{template_name}.txt"
        template_path.parent.mkdir(parents=True, exist_ok=True)

        with template_path.open("w", encoding="utf-8") as f:
            f.write(content)

        # Clear cache for this template
        cache_key = f"{category}/{template_name}"
        if cache_key in self._cache:
            del self._cache[cache_key]

    def list_templates(self, category: str | None = None) -> dict[str, list]:
        """
        List available templates

        Args:
            category: Optional category filter

        Returns:
            Dictionary of category -> template names
        """
        templates = {}

        if category:
            category_dir = self.templates_dir / category
            if category_dir.exists():
                templates[category] = [f.stem for f in category_dir.glob("*.txt")]
        else:
            for category_dir in self.templates_dir.iterdir():
                if category_dir.is_dir():
                    templates[category_dir.name] = [
                        f.stem for f in category_dir.glob("*.txt")
                    ]

        return templates

    def clear_cache(self):
        """Clear the template cache"""
        self._cache.clear()


# Global prompt manager instance
prompt_manager = PromptManager()
