# src/libriscribe/agents/style_editor.py

import logging
from pathlib import Path

from libriscribe.utils.agent_context import task_prompt
from libriscribe.agents.agent_base import Agent
from libriscribe.utils.llm_client import LLMClient
from libriscribe.utils.manuscript_integrity import generate_manuscript, save_manuscript, scene_numbers, validate_manuscript
from libriscribe.utils.file_utils import read_markdown_file
from libriscribe.utils.prompts_context import format_style_profile_block

from libriscribe.knowledge_base import ProjectKnowledgeBase
from rich.console import Console
console = Console()
logger = logging.getLogger(__name__)
class StyleEditorAgent(Agent):
    """Refines the writing style of a chapter."""

    def __init__(self, llm_client: LLMClient):
        super().__init__("StyleEditorAgent", llm_client)
        self.llm_client = llm_client

    def execute(self, project_knowledge_base: ProjectKnowledgeBase, chapter_number: int) -> None:
        """Refines style based on project settings."""
        if not project_knowledge_base.project_dir:
            raise ValueError("project_dir not set on knowledge base.")
        revised_path = Path(project_knowledge_base.project_dir) / f"chapter_{chapter_number}_revised.md"
        original_path = Path(project_knowledge_base.project_dir) / f"chapter_{chapter_number}.md"
        chapter_path = str(revised_path if revised_path.exists() else original_path)
        chapter_content = read_markdown_file(chapter_path)
        if not chapter_content:
            raise ValueError(f"Chapter file is empty or not found: {chapter_path}")

        validate_manuscript(chapter_content)

        tone = getattr(project_knowledge_base, 'tone', 'Informative')
        target_audience = getattr(project_knowledge_base, 'target_audience', 'General')

        style_block = format_style_profile_block(project_knowledge_base.style_profile)

        console.print(f"🎨 [cyan]Polishing writing style for Chapter {chapter_number}...[/cyan]")
        prompt = task_prompt(
            "Polish chapter style without changing facts or scene structure",
            "Refine the chapter in {language} for {target_audience}, with tone {tone}. "
            "Use the style reference only where compatible with author requirements. "
            "Return only the complete revised chapter, preserving scene headings.",
            pkb=project_knowledge_base,
            fields={"language": project_knowledge_base.language, "tone": tone, "target_audience": target_audience},
            generated={"style_profile": style_block}, manuscript={"chapter_content": chapter_content},
        )
        try:
            revised_text = generate_manuscript(
                self.llm_client.generate_content, prompt,
                expected_scenes=scene_numbers(chapter_content),
                diagnostic_dir=project_knowledge_base.project_dir, diagnostic_agent="style_editor",
                diagnostic_client=self.llm_client, max_tokens=32000,
            )
            save_manuscript(revised_path, revised_text)
            console.print(f"[green]✅ Style improvements applied to Chapter {chapter_number}![/green]")
        except Exception as e:
            self.logger.exception(f"Error during style editing for {chapter_path}: {e}")
            raise
