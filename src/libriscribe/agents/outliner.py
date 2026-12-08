# src/libriscribe/agents/outliner.py

import logging
from pathlib import Path
from typing import Optional

from libriscribe.utils.agent_context import task_prompt
from libriscribe.utils.manuscript_integrity import contains_reasoning
from libriscribe.utils.structured_output import validated_generation, parse_chapters, parse_scenes
from libriscribe.utils.llm_client import LLMClient
from libriscribe.utils import prompts_context as prompts
from libriscribe.utils.prompts_context import format_style_profile_block
from libriscribe.agents.agent_base import Agent
from libriscribe.utils.assessment import save_assessment
from libriscribe.knowledge_base import ProjectKnowledgeBase, Chapter, Scene
from rich.console import Console

console = Console()

logger = logging.getLogger(__name__)


class OutlinerAgent(Agent):
    """Generates book outlines."""

    def __init__(self, llm_client: LLMClient):
        super().__init__("OutlinerAgent", llm_client)

    def execute(self, project_knowledge_base: ProjectKnowledgeBase, output_path: Optional[str] = None) -> None:
        """Generates a chapter outline and then iterates to generate scene outlines."""
        try:
            # --- Step 1: Determine max chapters based on book length FIRST ---
            max_chapters = self._get_max_chapters(project_knowledge_base)

            count_rule = (f"Generate EXACTLY {max_chapters} chapters."
                          if project_knowledge_base.book_length in ("Short Story", "Novella")
                          else f"Generate at most {max_chapters} chapters.")
            fields = {key: getattr(project_knowledge_base, key) for key in
                      ("genre", "title", "category", "language", "tone", "target_audience", "book_length")}
            initial_prompt = task_prompt(
                "Generate chapter outline", prompts.OUTLINE_PROMPT + "\n" + count_rule,
                pkb=project_knowledge_base, fields=fields,
                generated={"description": project_knowledge_base.description, "logline": project_knowledge_base.logline,
                           "style_profile": format_style_profile_block(project_knowledge_base.style_profile)},
            )

            console.print("📝 [cyan]Creating chapter outline...[/cyan]")
            def validate(raw):
                return raw, parse_chapters(raw, max_chapters, project_knowledge_base.book_length in ("Short Story", "Novella"))
            initial_outline, chapter_data = validated_generation(
                self.llm_client, initial_prompt, validate, agent="chapter_outline",
                directory=project_knowledge_base.project_dir, max_tokens=3000)
            # Stage all chapters and scenes before replacing prior project state.
            chapters = {item["chapter_number"]: Chapter(**item) for item in chapter_data}
            for chapter in chapters.values():
                if not self.generate_scene_outline(project_knowledge_base, chapter):
                    raise ValueError(f"Scene outline failed for Chapter {chapter.chapter_number}")
            # Do not publish a partial plan or silently report a failed file write.
            project_dir = project_knowledge_base.project_dir
            if output_path is None:
                if project_dir is None:
                    raise ValueError("project_dir is not set on knowledge base")
                output_path = str(Path(project_dir) / "outline.md")
            outline_path = Path(output_path)
            outline_path.parent.mkdir(parents=True, exist_ok=True)
            if project_dir:
                scenes_path = Path(project_dir) / "scenes.json"
                scenes_path.parent.mkdir(parents=True, exist_ok=True)
                scenes_data = {str(number): [scene.model_dump() for scene in chapter.scenes]
                               for number, chapter in chapters.items()}
                save_assessment(scenes_path, scenes_data)
                console.print(f"Scene outlines saved to: {scenes_path}")
            outline_path.write_text(initial_outline, encoding="utf-8")
            project_knowledge_base.chapters = chapters
            project_knowledge_base.num_chapters = len(chapters)
            project_knowledge_base.outline = initial_outline

            self.logger.info("Outline and scenes generated and saved to knowledge base and %s", output_path)

        except Exception:
            self.logger.exception("Error generating outline")
            console.print("[red]ERROR:[/red] Failed to generate outline. See log for details.")
            raise

    def _get_max_chapters(self, project_knowledge_base: ProjectKnowledgeBase) -> int:
        """Determine the maximum number of chapters based on book length and user preference."""
        pkb = project_knowledge_base
        if pkb.book_length == "Short Story":
            length_max = 2
        elif pkb.book_length == "Novella":
            length_max = 8
        else:
            length_max = 20

        # Only honor num_chapters when the user explicitly set it (num_chapters_str is the explicit signal).
        # The PKB default num_chapters=1 must not be treated as a user preference.
        num_ch_str = pkb.get("num_chapters_str", "")
        if not num_ch_str or str(num_ch_str) in ("0", ""):
            return length_max

        num_ch = pkb.num_chapters
        if isinstance(num_ch, tuple) and len(num_ch) == 2:
            user_max = max(num_ch)
        elif isinstance(num_ch, int) and num_ch > 0:
            user_max = num_ch
        else:
            user_max = None

        if user_max is not None:
            return min(user_max, length_max)
        return length_max

    def generate_scene_outline(self, project_knowledge_base: ProjectKnowledgeBase, chapter: Chapter) -> bool:
        """Generates the scene outline for a single chapter."""
        try:
            template = """
            Create a detailed outline for the scenes in Chapter {chapter_number}: {chapter_title}
            of a {genre} book titled "{title}"
            which is categorized as {category}.
            The book should be written in {language}.

            Book Description: {description}

            Chapter Summary: {chapter_summary}

            The outline should include a breakdown of 3-6 scenes for this chapter, with EACH scene having:
            * Scene Number: (e.g., Scene 1, Scene 2, etc.)
            * Summary: (A short description of what happens in the scene, 1-2 sentences)
            * Characters: (A list of the characters involved, separated by commas)
            * Setting: (Where the scene takes place)
            * Goal: (The purpose of the scene)
            * Emotional Beat: (The primary emotion conveyed in the scene)

            IMPORTANT: Format the scene outline using Markdown bullet points, as shown below:

            Scene 1:
                * Summary: [Scene summary here]
                * Characters: [Character 1, Character 2, ...]
                * Setting: [Scene setting]
                * Goal: [Scene goal]
                * Emotional Beat: [Scene emotional beat]

            Scene 2:
                * Summary: [Scene summary here]
                * Characters: [Character 1, Character 2, ...]
                * Setting: [Scene setting]
                * Goal: [Scene goal]
                * Emotional Beat: [Scene emotional beat]

            [Repeat for each scene, maintaining the exact same bullet point format]

            Be sure to include all main characters relevant to this chapter and create a natural flow between scenes.
            """

            scene_prompt = task_prompt(
                "Generate scene outline", template, pkb=project_knowledge_base,
                fields={"chapter_number": chapter.chapter_number, "genre": project_knowledge_base.genre,
                        "title": project_knowledge_base.title, "category": project_knowledge_base.category,
                        "language": project_knowledge_base.language},
                generated={"chapter_title": chapter.title, "description": project_knowledge_base.description,
                           "chapter_summary": chapter.summary,
                           "style_profile": format_style_profile_block(project_knowledge_base.style_profile)},
            )

            console.print(f"  Generating Scene Outline for Chapter {chapter.chapter_number}...")
            data = validated_generation(self.llm_client, scene_prompt, parse_scenes,
                                        agent="scene_outline", directory=project_knowledge_base.project_dir,
                                        max_tokens=2000)
            chapter.scenes = [Scene(**item) for item in data]
            return True

        except Exception:
            logger.exception("Error generating scene outline for chapter %d", chapter.chapter_number)
            return False

    def process_outline(self, project_knowledge_base: ProjectKnowledgeBase, outline_markdown: str, max_chapters: int) -> None:
        """Compatibility entry point: apply the same strict chapter contract."""
        if contains_reasoning(outline_markdown):
            raise ValueError("Reasoning in chapter outline")
        data = parse_chapters(outline_markdown, max_chapters,
                              project_knowledge_base.book_length in ("Short Story", "Novella"))
        project_knowledge_base.chapters = {item["chapter_number"]: Chapter(**item) for item in data}
        project_knowledge_base.num_chapters = len(data)
