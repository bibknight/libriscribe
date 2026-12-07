# src/libriscribe/agents/project_manager.py

import logging
import os
import re
import tempfile
from functools import wraps
from pathlib import Path
from typing import Any, cast

import typer  # Import typer

# For PDF generation
from fpdf import FPDF
from rich.console import Console

from libriscribe.agents.agent_base import Agent
from libriscribe.agents.chapter_writer import ChapterWriterAgent
from libriscribe.agents.character_generator import CharacterGeneratorAgent
from libriscribe.agents.concept_generator import ConceptGeneratorAgent
from libriscribe.agents.content_quality import ContentQualityAgent
from libriscribe.agents.content_reviewer import ContentReviewerAgent
from libriscribe.agents.editor import EditorAgent
from libriscribe.agents.fact_checker import FactCheckerAgent
from libriscribe.agents.formatting_optimized import (
    OptimizedFormattingAgent as FormattingAgent,
)
from libriscribe.agents.outliner import OutlinerAgent
from libriscribe.agents.pacing_agent import PacingAgent, PacingReport
from libriscribe.agents.plagiarism_checker import PlagiarismCheckerAgent
from libriscribe.agents.researcher import ResearcherAgent
from libriscribe.agents.style_editor import StyleEditorAgent
from libriscribe.agents.style_research import StyleResearchAgent
from libriscribe.agents.worldbuilding import WorldbuildingAgent
from libriscribe.knowledge_base import ProjectKnowledgeBase, Worldbuilding
from libriscribe.settings import Settings
from libriscribe.utils import prompts_context as prompts
from libriscribe.utils.editor import open_file_in_editor
from libriscribe.utils.file_utils import (
    is_nonempty_file,
    read_markdown_file,
    write_markdown_file,
)
from libriscribe.utils.llm_client import LLMClient
from libriscribe.utils.manuscript_integrity import validate_manuscript
from libriscribe.utils.assessment import save_assessment
from libriscribe.narrative.graph_builder import chapter_source
from libriscribe.utils.model_routing import parse_fallback_chain_string
from libriscribe.utils.project_status import ProjectWriteBusy, get_stage_status, project_write_lock, update_stage_status
from libriscribe.workflow_state import inspect_project_progress

console = Console()

logger = logging.getLogger(__name__)


def _serialized_project_write(method):
    """Share the service's OS lock for direct interactive CLI writes."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if not self.project_dir or getattr(self, "_service_write_lock_held", False):
            return method(self, *args, **kwargs)
        try:
            with project_write_lock(self.project_dir):
                return method(self, *args, **kwargs)
        except ProjectWriteBusy:
            raise RuntimeError("Another LibriScribe write is already running for this project.") from None
    return wrapped


class ProjectManagerAgent:
    """Manages the book creation process."""

    def __init__(self, llm_client: LLMClient | None = None):
        self.settings: Settings = Settings()
        self.project_knowledge_base: ProjectKnowledgeBase | None = None
        self.project_dir: Path | None = None
        self.llm_client: LLMClient | None = llm_client
        self.agents: dict[str, Agent] = {}
        self.logger: logging.Logger = logging.getLogger(self.__class__.__name__)
        from libriscribe.retrieval.search_service import NullSearchService
        self.search_service = NullSearchService()


    def initialize_llm_client(self, llm_provider: str, model_name: str | None = None):
        """Initializes the LLMClient and agents."""
        self.llm_client = LLMClient(llm_provider)
        if model_name:
            self.llm_client.set_model(model_name)
        self.agents = {
            "content_reviewer": ContentReviewerAgent(self.llm_client),  # Pass client
            "content_quality": ContentQualityAgent(self.llm_client),
            "concept_generator": ConceptGeneratorAgent(self.llm_client),
            "outliner": OutlinerAgent(self.llm_client),
            "character_generator": CharacterGeneratorAgent(self.llm_client),
            "worldbuilding": WorldbuildingAgent(self.llm_client),
            "chapter_writer": ChapterWriterAgent(self.llm_client),
            "editor": EditorAgent(self.llm_client),
            "researcher": ResearcherAgent(self.llm_client),
            "formatting": FormattingAgent(self.llm_client),
            "style_editor": StyleEditorAgent(self.llm_client),
            "style_research": StyleResearchAgent(self.llm_client),
            "plagiarism_checker": PlagiarismCheckerAgent(self.llm_client),
            "fact_checker": FactCheckerAgent(self.llm_client),
            "pacing": PacingAgent(self.llm_client),
        }

    def initialize_project_with_data(self, project_data: ProjectKnowledgeBase):
        """Initializes a project using the ProjectKnowledgeBase object."""
        self.project_dir = Path(self.settings.projects_dir) / project_data.project_name
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.project_knowledge_base = project_data
        self.project_knowledge_base.project_dir = self.project_dir

        # Ensure worldbuilding is None if not needed
        if not self.project_knowledge_base.worldbuilding_needed:
            self.project_knowledge_base.worldbuilding = None

        self.save_project_data()
        self.initialize_retrieval()
        self.logger.info(f"🚀 Initialized project: {project_data.project_name}")

        console.print(
            f"✨ Project [green]'{project_data.project_name}'[/green] initialized successfully!"
        )

    def _sync_project_status(self):
        if not self.project_dir or not self.project_knowledge_base:
            return

        progress = inspect_project_progress(
            self.project_dir, self.project_knowledge_base
        )
        states = {
            "concept": "complete" if progress.concept_complete else "pending",
            "outline": "complete" if progress.outline_complete else "pending",
            "characters": "complete" if progress.characters_complete else (
                "pending" if progress.characters_required else "skipped"),
            "worldbuilding": "complete" if progress.worldbuilding_complete else (
                "pending" if progress.worldbuilding_required else "skipped"),
            "chapters": "complete" if not progress.missing_chapters and progress.chapter_numbers_complete
                else ("in_progress" if progress.chapter_numbers_complete else "pending"),
            "formatting": "complete" if progress.manuscript_exists else "pending",
        }
        for stage, status in states.items():
            previous = get_stage_status(self.project_dir, stage)
            if previous.get("status") in {"failed", "in_progress"}:
                status = previous["status"]
            extra = {}
            if stage == "chapters":
                extra = dict(completed_chapters=progress.chapter_numbers_complete,
                             missing_chapters=progress.missing_chapters,
                             total_expected=len(progress.chapter_numbers_complete) + len(progress.missing_chapters))
            update_stage_status(self.project_dir, stage, status, **extra)

    def _mark_stage_started(self, stage_name: str, **extra: object) -> None:
        if self.project_dir:
            _ = update_stage_status(
                self.project_dir, stage_name, "in_progress", **extra
            )

    def _mark_stage_failed(self, stage_name: str, message: str = "") -> None:
        if self.project_dir:
            _ = update_stage_status(
                self.project_dir,
                stage_name,
                "failed",
                message="Stage failed; inspect the local log.",
            )

    def _mark_stage_finished(self, stage_name: str) -> None:
        if not self.project_dir or not self.project_knowledge_base:
            raise RuntimeError("Project not initialized.")
        # Inspect artifacts without letting a previous failure mask this successful attempt.
        progress = inspect_project_progress(self.project_dir, self.project_knowledge_base)
        if stage_name == "chapters":
            update_stage_status(self.project_dir, stage_name,
                "in_progress" if progress.missing_chapters else "complete",
                completed_chapters=progress.chapter_numbers_complete,
                missing_chapters=progress.missing_chapters)
            return
        stage_complete_map = {
            "concept": progress.concept_complete,
            "outline": progress.outline_complete,
            "characters": progress.characters_complete,
            "worldbuilding": progress.worldbuilding_complete,
        }
        if not stage_complete_map.get(stage_name, False):
            self._mark_stage_failed(stage_name, "Stage did not complete successfully.")
            raise RuntimeError(f"{stage_name} did not produce required project data.")
        update_stage_status(self.project_dir, stage_name, "complete", message="")

    def save_project_data(self):
        """Saves project data using the ProjectKnowledgeBase object."""
        if self.project_knowledge_base and self.project_dir:
            try:
                # Debug logs before save
                logger.info("Saving project data...")

                # Clean up worldbuilding fields before saving
                if not self.project_knowledge_base.worldbuilding_needed:
                    self.project_knowledge_base.worldbuilding = None
                elif self.project_knowledge_base.worldbuilding:
                    category = self.project_knowledge_base.category.lower()
                    if category == "fiction":
                        fields_to_keep = [
                            "geography",
                            "culture_and_society",
                            "history",
                            "rules_and_laws",
                            "technology_level",
                            "magic_system",
                            "key_locations",
                            "important_organizations",
                            "flora_and_fauna",
                            "languages",
                            "religions_and_beliefs",
                            "economy",
                            "conflicts",
                        ]
                    elif category == "non-fiction":
                        fields_to_keep = [
                            "setting_context",
                            "key_figures",
                            "major_events",
                            "underlying_causes",
                            "consequences",
                            "relevant_data",
                            "different_perspectives",
                            "key_concepts",
                        ]
                    elif category == "business":
                        fields_to_keep = [
                            "industry_overview",
                            "target_audience",
                            "market_analysis",
                            "business_model",
                            "marketing_and_sales_strategy",
                            "operations",
                            "financial_projections",
                            "management_team",
                            "legal_and_regulatory_environment",
                            "risks_and_challenges",
                            "opportunities_for_growth",
                        ]
                    elif category == "research paper":
                        fields_to_keep = [
                            "introduction",
                            "literature_review",
                            "methodology",
                            "results",
                            "discussion",
                            "conclusion",
                            "references",
                            "appendices",
                        ]
                    else:
                        fields_to_keep = []

                    if fields_to_keep:
                        clean_worldbuilding = Worldbuilding()
                        for field in fields_to_keep:
                            value = getattr(
                                self.project_knowledge_base.worldbuilding, field, None
                            )
                            if value and isinstance(value, str) and value.strip():
                                setattr(clean_worldbuilding, field, value)

                        self.project_knowledge_base.worldbuilding = clean_worldbuilding

                file_path = str(self.project_dir / "project_data.json")
                self.project_knowledge_base.save_to_file(file_path)

                # Verify save
                if Path(file_path).exists():
                    self._sync_project_status()
                    self.refresh_retrieval_index()
                else:
                    raise RuntimeError(f"Project data was not saved: {file_path}")

            except Exception as e:
                logger.exception(f"Error saving project data: {e}")
                print("ERROR: Failed to save project data. See log.")
                raise
        else:
            raise RuntimeError("Attempted to save project data before initialization.")

    def load_project_data(self, project_name: str):
        """Loads project data."""
        self.project_dir = Path(self.settings.projects_dir) / project_name
        project_data_path = self.project_dir / "project_data.json"
        if project_data_path.exists():
            data = ProjectKnowledgeBase.load_from_file(str(project_data_path))
            if data:
                self.project_knowledge_base = data
                # CRITICAL: Set project_dir in project_knowledge_base
                self.project_knowledge_base.project_dir = self.project_dir
                self.initialize_retrieval()
            else:
                raise ValueError("Failed to load or validate project data.")


        else:
            raise FileNotFoundError(
                f"Project data not found for project: {project_name}"
            )

    def _get_model_for_agent(self, agent_name: str) -> str | None:
        if not self.project_knowledge_base:
            return self.llm_client.model if self.llm_client else None

        agent_models = self.project_knowledge_base.agent_models
        project_model = self.project_knowledge_base.model

        if agent_name in agent_models and agent_models[agent_name].strip():
            return agent_models[agent_name].strip()
        if project_model and project_model.strip():
            return project_model.strip()
        if self.llm_client:
            return self.llm_client.default_model
        return None

    def _get_fallback_chain_for_agent(self, agent_name: str) -> list[str] | None:
        if self.project_knowledge_base:
            agent_fallback_chains = self.project_knowledge_base.agent_fallback_chains
            if agent_name in agent_fallback_chains:
                return [
                    item.strip()
                    for item in agent_fallback_chains[agent_name]
                    if str(item).strip()
                ]

            project_fallback_chain = self.project_knowledge_base.fallback_chain
            if project_fallback_chain:
                return [
                    item.strip() for item in project_fallback_chain if str(item).strip()
                ]

        if self.llm_client:
            return parse_fallback_chain_string(self.llm_client.settings.fallback_chain)
        return None

    def run_agent(self, agent_name: str, *args: object, **kwargs: object) -> None:
        """Runs a specific agent, passing project_data."""
        if agent_name not in self.agents:
            raise RuntimeError(f"Agent '{agent_name}' not found.")

        agent = self.agents[agent_name]
        agent_executor = cast(Any, agent)
        if self.llm_client:
            selected_model = self._get_model_for_agent(agent_name)
            if selected_model:
                self.llm_client.set_model(selected_model)
            self.llm_client.set_fallback_chain(
                self._get_fallback_chain_for_agent(agent_name)
            )
        # Pass project_knowledge_base to agents that need it
        if agent_name in [
            "concept_generator",
            "outliner",
            "character_generator",
            "worldbuilding",
            "chapter_writer",
            "editor",
            "style_editor",
        ]:
            if self.project_knowledge_base:
                try:
                    result = agent_executor.execute(
                        project_knowledge_base=self.project_knowledge_base,
                        *args,
                        **kwargs,
                    )  # Pass project_knowledge_base
                    if agent_name == "concept_generator" and not result:
                        raise RuntimeError("Concept generator returned no concept.")
                except Exception as e:
                    logger.exception(f"Error running agent {agent_name}: {e}")
                    print(f"ERROR: Agent {agent_name} failed. See log for details.")
                    stage = {
                        "concept_generator": "concept", "outliner": "outline",
                        "character_generator": "characters", "worldbuilding": "worldbuilding",
                        "chapter_writer": "chapters", "editor": "chapters", "style_editor": "chapters",
                    }[agent_name]
                    self._mark_stage_failed(stage, str(e))
                    raise
            else:
                raise RuntimeError(f"Project data not initialized before running {agent_name}.")
        else:  # Other agents
            try:
                agent_executor.execute(*args, **kwargs)
            except Exception as e:
                logger.exception(f"Error running agent {agent_name}: {e}")
                print(f"ERROR: Agent {agent_name} failed. See log for details.")

    # --- Command Handlers (using ProjectKnowledgeBase) ---

    def generate_concept(self):
        """Generates a detailed book concept."""
        if self.project_knowledge_base is None:
            print("ERROR: No project initialized.")
            return
        self._mark_stage_started("concept")
        self.run_agent("concept_generator")  # type: ignore
        self.save_project_data()  # Save after update
        self._mark_stage_finished("concept")

    def run_style_research(self) -> None:
        """Run StyleResearchAgent once before outline if inspired_by is set."""
        if not self.project_knowledge_base:
            return
        if not self.project_knowledge_base.inspired_by:
            return
        agent = self.agents.get("style_research")
        if agent is None:
            return
        try:
            agent.execute(self.project_knowledge_base)  # type: ignore[attr-defined]
            self.save_project_data()
        except Exception:
            self.logger.exception("StyleResearchAgent failed; continuing without style profile.")

    @_serialized_project_write
    def generate_outline(self, output_path: str | None = None):
        """Generates a book outline."""
        self._mark_stage_started("outline")
        self.run_style_research()
        self.run_agent("outliner", output_path=output_path)  # type: ignore
        self.save_project_data()  # Save after update
        self._mark_stage_finished("outline")

    def generate_characters(self):
        """Generates character profiles."""
        self._mark_stage_started("characters")
        self.run_agent("character_generator")  # type: ignore
        self.save_project_data()  # save after update
        self._mark_stage_finished("characters")

    def generate_worldbuilding(self):
        """Generates worldbuilding details."""
        self._mark_stage_started("worldbuilding")
        self.run_agent("worldbuilding")  # type: ignore
        self.save_project_data()  # save after update
        self._mark_stage_finished("worldbuilding")

    @_serialized_project_write
    def write_chapter(self, chapter_number: int, output_path: str | None = None):
        """Writes a specific chapter."""
        if not self.project_dir:
            raise ValueError("Project directory is not initialized.")

        self._mark_stage_started("chapters", current_chapter=chapter_number)
        target = Path(output_path or self.project_dir / f"chapter_{chapter_number}.md")
        try:
            self.run_agent("chapter_writer", chapter_number=chapter_number, output_path=str(target))
            if not is_nonempty_file(target):
                raise RuntimeError(f"Chapter {chapter_number} was not saved.")
            self.save_project_data()
            self._mark_stage_finished("chapters")
        except Exception as exc:
            self._mark_stage_failed("chapters", str(exc))
            raise

    def write_and_review_chapter(self, chapter_number: int):
        """Keep a draft's review checkpoint until the required pipeline succeeds."""
        if not self.project_dir or not self.project_knowledge_base:
            raise RuntimeError("Project not initialized.")
        pending = set(get_stage_status(self.project_dir, "chapters").get("review_pending", []))
        retry_review = chapter_number in pending and self.does_chapter_exist(chapter_number)
        pending.add(chapter_number)
        self._mark_stage_started("chapters", current_chapter=chapter_number,
                                 review_pending=sorted(pending))
        try:
            if retry_review:
                draft = self.project_dir / f"chapter_{chapter_number}.md"
                validate_manuscript(draft.read_text(encoding="utf-8"))
                console.print(f"[cyan]Resuming review of saved Chapter {chapter_number}; draft preserved.[/cyan]")
            else:
                self.write_chapter(chapter_number)
            self._review_written_chapter(chapter_number)
            self.checkpoint()
            progress = inspect_project_progress(self.project_dir, self.project_knowledge_base)
            pending.remove(chapter_number)
            remaining = [n for n in progress.missing_chapters if n != chapter_number]
            complete = sorted(set(progress.chapter_numbers_complete) | {chapter_number})
            update_stage_status(self.project_dir, "chapters",
                "failed" if pending else ("in_progress" if remaining else "complete"),
                review_pending=sorted(pending), completed_chapters=complete,
                missing_chapters=remaining, message="")
        except Exception as exc:
            self._mark_stage_failed("chapters", str(exc))
            raise

    def _review_written_chapter(self, chapter_number: int):
        self.review_content(chapter_number)  # Review for content issues

        if (
            self.project_knowledge_base
            and self.project_knowledge_base.review_preference == "AI"
        ):
            # Run pacing analysis across all chapters written so far
            written = [
                i for i in range(1, chapter_number + 1)
                if self.does_chapter_exist(i)
            ]
            pacing_report = self.run_pacing_analysis(written) if written else None
            pacing_guidance = ""
            if pacing_report is not None:
                pacing_guidance = PacingAgent.get_editor_guidance(pacing_report)
            else:
                console.print("[yellow]Pacing assessment unverified; proceeding without pacing guidance.[/yellow]")

            quality_guidance = ""
            quality_agent = self._quality_agent()
            quality_report = None
            if quality_agent is not None and self.project_knowledge_base:
                quality_report = quality_agent.execute(
                    project_knowledge_base=self.project_knowledge_base,
                    chapter_number=chapter_number, original=True,
                )
                if quality_report is not None:
                    quality_guidance = (
                        f"PROSE QUALITY FINDINGS (address in your edit):\n"
                        f"Overall score: {quality_report.overall_score:.2f}/1.0\n"
                        f"Priority fix: {quality_report.priority_fix}\n"
                        + "\n".join(
                            f"- {ax.name} ({ax.score:.2f}): {ax.recommendation}"
                            for ax in quality_report.axes
                            if ax.score < 0.7
                        )
                    )

            self.edit_chapter(chapter_number, pacing_guidance=pacing_guidance, quality_guidance=quality_guidance)
            self.edit_style(chapter_number)
            self._verify_final_quality(chapter_number, quality_report)
        elif (
            self.project_knowledge_base
            and self.project_knowledge_base.review_preference == "Human"
        ):
            if not self.project_dir:
                print("ERROR: Project directory not initialized.")
                return
            chapter_path = str(self.project_dir / f"chapter_{chapter_number}.md")
            console.print(f"\n📄 Chapter {chapter_number} ready for review!")
            if typer.confirm("Do you want to review and edit this chapter now?"):
                open_file_in_editor(chapter_path)
                print("\nOpened chapter for editing.")
            # Even for human review, we might want style editing
            if typer.confirm("Do you want AI to refine the writing style?"):
                self.edit_style(chapter_number)

        # Only publish facts from the final saved version after editing/polishing.
        self.update_narrative_graph(chapter_number)
        self.check_narrative_violations(chapter_number)

    def _quality_agent(self):
        """Use the configured quality route for both chapter assessments."""
        agent = self.agents.get("content_quality")
        if agent is not None and self.llm_client:
            model = self._get_model_for_agent("content_quality")
            if model:
                self.llm_client.set_model(model)
            self.llm_client.set_fallback_chain(self._get_fallback_chain_for_agent("content_quality"))
        return cast(Any, agent)

    def _verify_final_quality(self, chapter_number: int, baseline) -> None:
        """Compare draft and polished revision. Optional assessment failure is explicit.

        Do not discard structurally valid revisions based on missing evidence.
        A measured regression restores the original as the preferred version,
        preserving the rejected candidate separately for author inspection.
        """
        agent = self._quality_agent()
        if agent is None or not self.project_knowledge_base or not self.project_dir:
            console.print("[yellow]Final quality unverified: assessor unavailable.[/yellow]")
            return
        candidate = agent.execute(self.project_knowledge_base, chapter_number)
        if baseline is None or candidate is None:
            console.print(f"[yellow]Chapter {chapter_number} quality comparison unverified; retaining structurally valid version.[/yellow]")
            return
        revised = self.project_dir / f"chapter_{chapter_number}_revised.md"
        if not revised.exists():
            return
        _, original_source = agent._read_source(self.project_dir, chapter_number, True)
        _, revised_source = chapter_source(self.project_dir, chapter_number)
        if baseline.source != original_source or candidate.source != revised_source:
            console.print("[yellow]Quality comparison unverified: manuscript changed.[/yellow]")
            return
        if candidate.overall_score >= baseline.overall_score:
            console.print(f"Chapter {chapter_number} quality comparison: {baseline.overall_score:.3f} -> {candidate.overall_score:.3f}.")
            return
        # Preserve the rejected candidate exactly, including its original line endings.
        # A rename makes the unchanged original the preferred manuscript source.
        from uuid import uuid4
        suffix = uuid4().hex
        rejected = self.project_dir / f"chapter_{chapter_number}_rejected_quality_{suffix}.md"
        save_assessment(self.project_dir / f"quality_chapter_{chapter_number}_rejected_{suffix}.json",
                        candidate.model_dump() | {"archived_as": rejected.name})
        os.replace(revised, rejected)
        _, source = chapter_source(self.project_dir, chapter_number)
        final = baseline.model_copy(update={"source": source})
        save_assessment(self.project_dir / f"quality_chapter_{chapter_number}.json", final.model_dump())
        console.print(f"[yellow]Chapter {chapter_number} revision scored lower; restored original and archived rejected revision.[/yellow]")

    @_serialized_project_write
    def edit_chapter(self, chapter_number: int, pacing_guidance: str = "", quality_guidance: str = "", output_path: str | None = None) -> None:
        """Refines an existing chapter (Editor Agent)."""
        self.run_agent("editor", chapter_number=chapter_number, pacing_guidance=pacing_guidance, quality_guidance=quality_guidance, output_path=output_path)
        self.save_project_data()

    def run_pacing_analysis(self, chapter_numbers: list[int]) -> "PacingReport | None":
        """Runs PacingAgent over given chapters and returns the report."""
        if not self.project_knowledge_base:
            console.print("[red]ERROR: Project not initialized.[/red]")
            return None
        agent = self.agents.get("pacing")
        if agent is None:
            console.print("[red]ERROR: pacing agent not registered.[/red]")
            return None
        if self.llm_client:
            selected_model = self._get_model_for_agent("pacing")
            if selected_model:
                self.llm_client.set_model(selected_model)
            self.llm_client.set_fallback_chain(
                self._get_fallback_chain_for_agent("pacing")
            )
        return cast(Any, agent).execute(
            project_knowledge_base=self.project_knowledge_base,
            chapter_numbers=chapter_numbers,
        )

    def analyze_quality(self, chapter_number: int) -> None:
        """Runs ContentQualityAgent on the chapter and prints a summary to console."""
        from typing import cast, Any
        if not self.project_knowledge_base:
            console.print("[red]ERROR: Project not initialized.[/red]")
            return
        agent = self.agents.get("content_quality")
        if agent is None:
            console.print("[red]ERROR: content_quality agent not registered.[/red]")
            return
        if self.llm_client:
            selected_model = self._get_model_for_agent("content_quality")
            if selected_model:
                self.llm_client.set_model(selected_model)
            self.llm_client.set_fallback_chain(self._get_fallback_chain_for_agent("content_quality"))
        report = cast(Any, agent).execute(
            project_knowledge_base=self.project_knowledge_base,
            chapter_number=chapter_number,
        )
        if report is None:
            console.print(f"[red]Quality analysis failed for chapter {chapter_number}.[/red]")
            return
        console.print(f"\n[bold]Quality Report — Chapter {chapter_number}[/bold]  (overall: {report.overall_score:.2f})")
        for axis in report.axes:
            bar = "█" * round(axis.score * 10)
            console.print(f"  [cyan]{axis.name:<30}[/cyan] {bar:<10} {axis.score:.2f}")
            if axis.flagged_excerpts:
                console.print(f"    [dim]Flagged: {axis.flagged_excerpts[0][:80]}...[/dim]")
        console.print(f"\n[yellow]Priority fix:[/yellow] {report.priority_fix}")

    @_serialized_project_write
    def update_narrative_graph(self, chapter_number: int) -> None:
        """Required stage: propagate extraction failures to the review checkpoint."""
        if not self.project_knowledge_base or not self.project_dir or not self.llm_client:
            raise RuntimeError("Narrative extraction requires an initialized project and client.")
        from libriscribe.narrative.graph_builder import NarrativeGraphBuilder
        builder = NarrativeGraphBuilder(self.llm_client, self.project_dir, self.project_knowledge_base)
        try:
            facts = builder.extract_from_chapter(chapter_number)
        except Exception:
            console.print(f"[red]Narrative extraction failed for chapter {chapter_number}; continuity unverified.[/red]")
            raise
        self.logger.info("Narrative graph: %d verified facts from chapter %d.", len(facts), chapter_number)

    def check_narrative_violations(self, chapter_number: int) -> None:
        """Runs InvariantChecker on all scenes of the chapter and prints violations."""
        if not self.project_knowledge_base or not self.project_dir:
            console.print("[red]ERROR: Project not initialized.[/red]")
            return
        from libriscribe.narrative.models import NarrativeGraph
        from libriscribe.narrative.invariant_checker import InvariantChecker

        graph_path = self.project_dir / "narrative_graph.json"
        if graph_path.exists():
            try:
                graph = NarrativeGraph.load(graph_path)
            except Exception:
                self.logger.exception("Could not load narrative graph.")
                graph = NarrativeGraph.empty(self.project_knowledge_base.project_name)
        else:
            graph = NarrativeGraph.empty(self.project_knowledge_base.project_name)

        chapter = self.project_knowledge_base.get_chapter(chapter_number)
        if not chapter:
            console.print(f"[yellow]Chapter {chapter_number} not found in knowledge base.[/yellow]")
            return

        from libriscribe.narrative.graph_builder import verified_graph
        graph, missing = verified_graph(graph, self.project_dir, chapter_number)
        if missing or not chapter.scenes:
            console.print(f"[yellow]Continuity unverified for chapter {chapter_number}: missing/stale extraction for {missing} or missing scene plans.[/yellow]")
            return
        checker = InvariantChecker(graph)
        total_violations = 0
        for scene in chapter.scenes:
            violations = checker.check_scene(scene, chapter_number, self.project_knowledge_base)
            for v in violations:
                total_violations += 1
                tag = "[red]HARD[/red]" if v.severity == "hard" else "[yellow]SOFT[/yellow]"
                console.print(f"  {tag} Scene {scene.scene_number} — {v.description}")
                console.print(f"       [dim]Evidence (ch{v.established_chapter}): '{v.evidence_quote}'[/dim]")

        if total_violations == 0:
            console.print(f"[green]No prior-state scene-plan violations detected for chapter {chapter_number}.[/green]")
        else:
            console.print(f"\n[bold]{total_violations} violation(s) found for chapter {chapter_number}.[/bold]")

    @_serialized_project_write
    def format_book(self, output_path: str) -> list[Path]:
        """Export complete chapters; return only artifacts actually written in this run."""
        if not self.project_dir:
            raise RuntimeError("Project directory not initialized.")
        target = Path(output_path)
        self._mark_stage_started("formatting", artifact=target.name, artifacts=[])
        try:
            if not self.project_knowledge_base:
                raise RuntimeError("Project knowledge base not loaded.")
            if target.suffix not in {".md", ".pdf"}:
                raise ValueError("Output format must be .md or .pdf.")
            if target.suffix == ".pdf" and not self.llm_client:
                raise RuntimeError("LLM client not initialized.")
            chapter_status = get_stage_status(self.project_dir, "chapters")
            if chapter_status.get("review_pending") or chapter_status.get("status") == "failed":
                raise RuntimeError("Chapter generation or review is incomplete; export blocked.")
            total = self.project_knowledge_base.num_chapters
            if isinstance(total, tuple):
                total = total[1]
            if total < 1:
                raise RuntimeError("No chapters expected.")
            original, revised = [], []
            has_revised = False
            for number in range(1, total + 1):
                source = self.project_dir / f"chapter_{number}.md"
                text = source.read_text(encoding="utf-8")
                if not text.strip():
                    raise RuntimeError(f"Chapter {number} is empty.")
                validate_manuscript(text)
                original.append(text)
                revision = self.project_dir / f"chapter_{number}_revised.md"
                if revision.exists():
                    text = revision.read_text(encoding="utf-8")
                    if not text.strip():
                        raise RuntimeError(f"Revised chapter {number} is empty.")
                    validate_manuscript(text)
                    has_revised = True
                revised.append(text)
            original_target = target.with_name(f"{target.stem}_original{target.suffix}")
            outputs = [(original_target, original)]
            if has_revised:
                outputs.append((target, revised))
            title_page = self.create_title_page(self.project_knowledge_base)
            target.parent.mkdir(parents=True, exist_ok=True)
            # Do not publish any candidate until every requested candidate is verified.
            with tempfile.TemporaryDirectory(prefix=".libriscribe-export-", dir=target.parent) as directory:
                staged = []
                for destination, chapters in outputs:
                    candidate = Path(directory) / destination.name
                    content = "\n\n".join(chapters)
                    if target.suffix == ".md":
                        headings = []
                        for number, chapter in enumerate(chapters, 1):
                            match = re.search(r"^#{1,6}\s+(.+)$", chapter, re.MULTILINE)
                            heading = match.group(1) if match else f"Chapter {number}"
                            headings.append(f"{number}. {heading}")
                        toc = "# Table of Contents\n\n" + "\n".join(headings) + "\n\n---\n\n"
                        candidate.write_text(title_page + toc + content, encoding="utf-8")
                    else:
                        prompt = prompts.FORMATTING_PROMPT.format(
                            chapters=content, language=self.project_knowledge_base.language)
                        formatted = self.llm_client.generate_content(prompt, max_tokens=32000)
                        if not isinstance(formatted, str) or not formatted.strip():
                            raise RuntimeError("Formatter returned empty content.")
                        validate_manuscript(formatted)
                        self.markdown_to_pdf(title_page + formatted, str(candidate))
                        with candidate.open("rb") as stream:
                            if stream.read(5) != b"%PDF-":
                                raise RuntimeError("Invalid PDF header.")
                            stream.seek(max(0, candidate.stat().st_size - 1024))
                            if b"%%EOF" not in stream.read():
                                raise RuntimeError("Invalid PDF footer.")
                    if not is_nonempty_file(candidate):
                        raise RuntimeError(f"Export did not create {destination.name}.")
                    staged.append((candidate, destination))
                backups = {}
                published = []
                try:
                    for _, destination in staged:
                        if destination.is_symlink() or (destination.exists() and not destination.is_file()):
                            raise OSError(f"Not a regular export file: {destination.name}")
                    for _, destination in staged:
                        if destination.exists():
                            backup = Path(directory) / (destination.name + ".previous")
                            os.replace(destination, backup)
                            backups[destination] = backup
                    for candidate, destination in staged:
                        os.replace(candidate, destination)
                        published.append(destination)
                except OSError:
                    for destination in published:
                        destination.unlink(missing_ok=True)
                    for destination, backup in backups.items():
                        os.replace(backup, destination)
                    raise
            paths = [destination for destination, _ in outputs]
            update_stage_status(self.project_dir, "formatting", "complete",
                                artifacts=[path.name for path in paths], message="")
            return paths
        except Exception as exc:
            self._mark_stage_failed("formatting", str(exc))
            self.logger.exception("Error formatting book")
            raise

    def research(self, query: str):
        """Performs web research."""
        if not self.project_dir:
            print("ERROR: Project directory not initialized.")
            return
        self.run_agent(
            "researcher", query, str(self.project_dir / "research_results.md")
        )

    def edit_style(self, chapter_number: int):
        """Refines writing style."""
        self.run_agent("style_editor", chapter_number=chapter_number)
        self.save_project_data()

    def check_plagiarism(self, chapter_number: int):
        """Checks for plagiarism."""
        if not self.project_dir:
            print("ERROR: Project directory not initialized.")
            return
        chapter_path = str(self.project_dir / f"chapter_{chapter_number}.md")
        checker = cast(Any, self.agents["plagiarism_checker"])
        results = checker.execute(chapter_path)
        print(f"Plagiarism check results for chapter {chapter_number}: {results}")

    def check_facts(self, chapter_number: int):
        """Checks factual claims."""
        if not self.project_dir:
            print("ERROR: Project directory not initialized.")
            return
        chapter_path = str(self.project_dir / f"chapter_{chapter_number}.md")
        checker = cast(Any, self.agents["fact_checker"])
        results = checker.execute(chapter_path)
        print(f"Fact-check results for chapter {chapter_number}: {results}")

    def review_content(self, chapter_number: int):
        """Reviews chapter content."""
        if not self.project_dir:
            print("ERROR: Project directory not initialized.")
            return
        chapter_path = str(self.project_dir / f"chapter_{chapter_number}.md")
        reviewer = cast(Any, self.agents["content_reviewer"])
        results = reviewer.execute(chapter_path, self.project_knowledge_base) or {}
        if not isinstance(results, dict) or not isinstance(results.get("review"), str) or not results["review"].strip():
            raise RuntimeError(f"Content review failed for chapter {chapter_number}.")
        review_text = (
            results.get("review", "No review available.")
            if isinstance(results, dict)
            else str(results)
        )
        print(f"Content review results for chapter {chapter_number}:\n{review_text}")

    def does_chapter_exist(self, chapter_number: int) -> bool:
        """Checks if a chapter file exists and contains content."""
        if not self.project_dir:
            return False
        chapter_path = self.project_dir / f"chapter_{chapter_number}.md"
        return is_nonempty_file(chapter_path)

    def checkpoint(self):
        """Saves the current project state silently."""
        try:
            self.save_project_data()  # This should not output anything to console
        except Exception as e:
            logger.error(f"Checkpoint failed: {e}")
            raise

    def create_title_page(
        self, project_knowledge_base: ProjectKnowledgeBase
    ) -> str:  # now accepts ProjectKnowledgeBase
        """Creates a Markdown title page."""
        title = project_knowledge_base.title
        author = str(project_knowledge_base.get("author", "Unknown Author"))
        genre = project_knowledge_base.genre
        language = project_knowledge_base.language
        title_page = f"# {title}\n\n"
        # Check language for different title page formats
        if language == "English":
            title_page += f"## By {author}\n\n"
            title_page += f"**Genre:** {genre}\n\n"
        elif language == "Brazilian Portuguese":
            title_page += f"## Por {author}\n\n"
            title_page += f"**Gênero:** {genre}\n\n"
        # Add other language variations as needed
        else:
            # Default to English if language not specifically handled
            title_page += f"## By {author}\n\n"
            title_page += f"**Genre:** {genre}\n\n"

        return title_page

    def markdown_to_pdf(self, markdown_text: str, output_path: str):
        """Converts the formatted markdown to PDF"""
        pdf = FPDF()
        pdf.add_page()
        # Reset the horizontal cursor before each wrapped line. This works with
        # both PyFPDF and fpdf2, whose multi_cell cursor defaults differ.
        for line in markdown_text.split("\n"):
            pdf.set_x(pdf.l_margin)
            if not line.strip():
                pdf.ln(10)
                continue
            if line.startswith("# "):
                pdf.set_font("Helvetica", "B", 16)
                line = line[2:]
            elif line.startswith("## "):
                pdf.set_font("Helvetica", "B", 14)
                line = line[3:]
            else:
                pdf.set_font("Helvetica", size=12)
            pdf.multi_cell(0, 10, line)
        pdf.output(output_path)

    def initialize_retrieval(self) -> None:
        """Initializes the retrieval search service conditionally."""
        if not self.project_knowledge_base or not self.project_dir:
            from libriscribe.retrieval.search_service import NullSearchService
            self.search_service = NullSearchService()
            return

        ret_config = getattr(self.project_knowledge_base, "retrieval", None)
        if not ret_config or not ret_config.enabled:
            from libriscribe.retrieval.search_service import NullSearchService
            self.search_service = NullSearchService()
            return

        try:
            from libriscribe.retrieval.search_service import SearchServiceImpl
            self.search_service = SearchServiceImpl(self.project_dir, ret_config)
            self.logger.info("Initialized retrieval search service.")
        except Exception as e:
            self.logger.warning(f"Could not load retrieval search service: {e}. Falling back.")
            from libriscribe.retrieval.search_service import NullSearchService
            self.search_service = NullSearchService()

    def rebuild_retrieval_index(self) -> None:
        """Fully rebuilds the retrieval indexes for the current project."""
        if not self.project_knowledge_base or not self.project_dir:
            return

        ret_config = getattr(self.project_knowledge_base, "retrieval", None)
        if not ret_config or not ret_config.enabled:
            return

        try:
            from libriscribe.retrieval.index_manager import IndexManager
            manager = IndexManager(self.project_knowledge_base, self.project_dir, ret_config)
            manager.rebuild_index()
            # Reload search service to pick up newly built indexes
            self.initialize_retrieval()
            self.logger.info("Rebuilt retrieval index successfully.")
        except Exception as e:
            self.logger.exception(f"Failed to rebuild retrieval index: {e}")

    def refresh_retrieval_index(self) -> None:
        """Refreshes the retrieval indexes incrementally if there are modifications."""
        if not self.project_knowledge_base or not self.project_dir:
            return

        ret_config = getattr(self.project_knowledge_base, "retrieval", None)
        if not ret_config or not ret_config.enabled or not ret_config.auto_index:
            return

        try:
            from libriscribe.retrieval.index_manager import IndexManager
            manager = IndexManager(self.project_knowledge_base, self.project_dir, ret_config)
            if manager.refresh_index():
                # Reload search service to pick up updated indexes
                self.initialize_retrieval()
                self.logger.info("Refreshed retrieval index successfully.")
        except Exception as e:
            self.logger.exception(f"Failed to refresh retrieval index: {e}")

