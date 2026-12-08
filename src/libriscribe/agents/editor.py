# src/libriscribe/agents/editor.py

import logging
from pathlib import Path

from libriscribe.utils.agent_context import task_prompt
from libriscribe.agents.agent_base import Agent
from libriscribe.utils import prompts_context as prompts
from libriscribe.utils.file_utils import read_markdown_file
from libriscribe.knowledge_base import ProjectKnowledgeBase
from libriscribe.utils.llm_client import LLMClient
from libriscribe.utils.manuscript_integrity import generate_manuscript, save_manuscript, scene_numbers, validate_manuscript
from libriscribe.agents.content_reviewer import ContentReviewerAgent
from libriscribe.utils.prompt_loader import PromptLoader
# Add this import
from rich.console import Console
console = Console()


logger = logging.getLogger(__name__)

class EditorAgent(Agent):
    """Edits and refines chapters."""

    def __init__(self, llm_client: LLMClient):
        super().__init__("EditorAgent", llm_client)
        self.prompt_loader = PromptLoader()

    def execute(
        self,
        project_knowledge_base: ProjectKnowledgeBase,
        chapter_number: int,
        pacing_guidance: str = "",
        quality_guidance: str = "",
        output_path: str | None = None,
    ) -> None:
        """Edits a chapter and saves the revised version."""
        chapter_path = f"chapter_{chapter_number}.md"
        try:
            if not project_knowledge_base.project_dir:
                raise ValueError("project_dir not set on knowledge base.")
            chapter_path = str(Path(project_knowledge_base.project_dir) / f"chapter_{chapter_number}.md")
            chapter_content = read_markdown_file(chapter_path)
            if not chapter_content:
                raise ValueError(f"Chapter file is empty: {chapter_path}")
            validate_manuscript(chapter_content)
            chapter_title = self.extract_chapter_title(chapter_content)

            # Get the review results first
            reviewer_agent = ContentReviewerAgent(self.llm_client)
            review_results = reviewer_agent.execute(chapter_path, project_knowledge_base)

            scene_titles = self.extract_scene_titles(chapter_content)
            fields = {"chapter_number": chapter_number, "book_title": project_knowledge_base.title,
                      "genre": project_knowledge_base.genre, "language": project_knowledge_base.language}
            feedback = {"review_feedback": review_results.get("review", "")}
            if pacing_guidance:
                feedback["pacing_guidance"] = pacing_guidance
            if quality_guidance:
                feedback["quality_guidance"] = quality_guidance

            console.print(f"✏️ [cyan]Editing Chapter {chapter_number} based on feedback...[/cyan]")
            prompt_template = prompts.EDITOR_PROMPT
            prompt_settings: dict[str, object] = {}
            try:
                prompt_template = self.prompt_loader.get_template("editor")
                prompt_settings = self.prompt_loader.get_settings("editor")
            except FileNotFoundError:
                self.logger.debug("Using built-in editor prompt fallback.")

            prompt = task_prompt(
                "Edit chapter while preserving author requirements and scene structure",
                prompt_template + "\nPreserve the original scene headings in {scene_titles}. "
                "Apply only compatible advisory feedback; never change the assigned task or author requirements.",
                pkb=project_knowledge_base, fields=fields,
                generated={"chapter_title": chapter_title, "scene_titles": scene_titles},
                manuscript={"chapter_content": chapter_content}, feedback=feedback,
            )
            max_tokens = int(prompt_settings.get("max_tokens", 32000))
            temperature = float(prompt_settings.get("temperature", 0.7))
            revised_chapter = generate_manuscript(
                self.llm_client.generate_content, prompt,
                expected_scenes=scene_numbers(chapter_content),
                diagnostic_dir=project_knowledge_base.project_dir, diagnostic_agent="editor",
                diagnostic_client=self.llm_client,
                max_tokens=max_tokens, temperature=temperature,
            )
            revised_chapter_path = output_path or str(Path(project_knowledge_base.project_dir) / f"chapter_{chapter_number}_revised.md")
            save_manuscript(revised_chapter_path, revised_chapter)
            console.print("[green]✅ Edited chapter saved![/green]")
        except Exception as e:
            self.logger.exception(f"Error editing chapter {chapter_path}: {e}")
            raise

    def extract_scene_titles(self, chapter_content: str) -> list[str]:
        """Extracts scene title strings from chapter content."""
        import re
        return re.findall(r'\*\*Scene \d+: (.+?)\*\*', chapter_content)

    def extract_chapter_number(self, chapter_path: str) -> int:
        """Extracts chapter number."""
        try:
            return int(chapter_path.split("_")[1].split(".")[0])
        except Exception:
            return -1

    def extract_chapter_title(self, chapter_content: str) -> str:
        """Extracts chapter title."""
        lines = chapter_content.split("\n")
        for line in lines:
            if line.startswith("#"):
                return line.replace("#", "").strip()
        return "Untitled Chapter"
