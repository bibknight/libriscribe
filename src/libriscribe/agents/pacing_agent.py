"""PacingAgent: cross-chapter arc analysis across 5 pacing axes."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from libriscribe.utils.agent_context import task_prompt
from libriscribe.agents.agent_base import Agent
from libriscribe.knowledge_base import ProjectKnowledgeBase
from libriscribe.utils.llm_client import LLMClient
from libriscribe.utils.assessment import save_assessment, validate_axes
from libriscribe.narrative.graph_builder import chapter_source
from libriscribe.utils.manuscript_integrity import validate_manuscript
from libriscribe.utils.structured_output import validated_generation, strict_json

logger = logging.getLogger(__name__)

_PACING_THRESHOLD = 0.70
PACING_AXES = ("tension_escalation", "act_structure", "chapter_length_consistency",
               "emotional_beat_variety", "narrative_momentum")

_PACING_PROMPT = """\
You are an expert developmental editor analysing pacing across a multi-chapter manuscript.

Book: "{title}" | Genre: {genre} | Language: {language}

Evaluate the chapters below across exactly 5 pacing axes.
For each axis produce ONLY a JSON object with these exact fields:
  "name"                : axis name (exactly as listed)
  "score"               : float 0.0-1.0, 1.0 = ideal pacing
  "chapter_assessments" : list of up to 3 short strings noting chapter-specific issues
  "recommendation"      : one actionable sentence for the editor

Axes:
1. tension_escalation — do stakes/tension rise meaningfully from chapter to chapter? Flat or declining = low score.
2. act_structure — are inciting incident (~ch1-2), midpoint (~50%), dark night (~75%), climax (~90%) structurally clear? Score 1.0 = clean three-act shape.
3. chapter_length_consistency — are chapter word-counts within 30% of each other? Outliers = low score. Score 1.0 = uniform lengths.
4. emotional_beat_variety — do consecutive chapters vary emotional register (tense/tender/comic/tragic)? Three+ identical beats in a row = low score.
5. narrative_momentum — does each chapter end with a hook or open question pulling the reader forward? Score 1.0 = all chapters have forward pull.

Return ONLY a JSON object with a single key "axes" whose value is a list of 5 axis objects in the order above. No other text.

Chapters (ordered):
---
{chapter_texts}
---
"""

_CHAPTER_SEPARATOR = "\n\n### CHAPTER {n} ###\n\n"


class PacingAxis(BaseModel):
    name: str
    score: float
    chapter_assessments: list[str]
    recommendation: str


class PacingReport(BaseModel):
    chapter_numbers: list[int]
    axes: list[PacingAxis]
    overall_score: float
    priority_fix: str
    status: str = "succeeded"
    chapter_sources: dict[int, str] = Field(default_factory=dict)


class PacingAgent(Agent):
    """Analyses cross-chapter arc for tension, structure, momentum, and beat variety."""

    def __init__(self, llm_client: LLMClient) -> None:
        super().__init__("PacingAgent", llm_client)

    def execute(
        self,
        project_knowledge_base: ProjectKnowledgeBase,
        chapter_numbers: list[int],
    ) -> Optional[PacingReport]:
        """Analyse pacing across given chapters. Returns None on failure."""
        if not project_knowledge_base.project_dir:
            self.logger.error("project_dir not set on knowledge base.")
            return None

        project_dir = Path(project_knowledge_base.project_dir)
        report_path = project_dir / "pacing_report.json"
        sources = {}
        try:
            if not chapter_numbers or len(set(chapter_numbers)) != len(chapter_numbers):
                raise ValueError("Expected distinct chapter numbers")
            chapters = {}
            for number in sorted(chapter_numbers):
                text, sources[number] = chapter_source(project_dir, number)
                if not text.strip():
                    raise ValueError(f"Chapter {number} is empty")
                validate_manuscript(text)
                chapters[number] = text
            combined = "".join(_CHAPTER_SEPARATOR.format(n=n) + text for n, text in chapters.items())
            prompt = task_prompt("Assess manuscript pacing only", _PACING_PROMPT, pkb=project_knowledge_base,
                                 fields={"title": project_knowledge_base.title, "genre": project_knowledge_base.genre,
                                         "language": project_knowledge_base.language},
                                 manuscript={"chapter_texts": combined})
            items = validated_generation(self.llm_client, prompt,
                                         lambda raw: validate_axes(strict_json(raw), PACING_AXES, "chapter_assessments"),
                                         agent="pacing", directory=project_dir, json_output=True, max_tokens=4000, temperature=0.7)
            if any(chapter_source(project_dir, n)[1] != source for n, source in sources.items()):
                raise ValueError("Chapter changed during pacing assessment")
            axes = [PacingAxis(**item) for item in items]
            report = PacingReport(chapter_numbers=list(chapters), axes=axes,
                                  overall_score=sum(a.score for a in axes) / len(axes),
                                  priority_fix=min(axes, key=lambda a: a.score).recommendation,
                                  chapter_sources=sources)
            data = report.model_dump()
        except Exception as exc:
            self.logger.warning("Pacing assessment unverified: %s", exc)
            report = None
            data = {"status": "failed", "chapter_numbers": chapter_numbers,
                    "chapter_sources": sources, "error": str(exc)}
        save_assessment(report_path, data)
        return report

    @staticmethod
    def get_editor_guidance(report: PacingReport) -> str:
        """Return a PACING GUIDANCE block for injection into the editor prompt."""
        low_axes = [a for a in report.axes if a.score < _PACING_THRESHOLD]
        if not low_axes:
            return ""
        lines = ["PACING GUIDANCE (cross-chapter arc issues to address in this chapter):"]
        for axis in sorted(low_axes, key=lambda a: a.score):
            lines.append(f"- [{axis.name} score={axis.score:.2f}] {axis.recommendation}")
            for note in axis.chapter_assessments[:2]:
                lines.append(f"  Context: {note}")
        return "\n".join(lines)
