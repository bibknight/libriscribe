"""ContentQualityAgent: measures prose quality across 5 axes for a single chapter."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from libriscribe.utils.agent_context import task_prompt
from libriscribe.agents.agent_base import Agent
from libriscribe.knowledge_base import ProjectKnowledgeBase
from libriscribe.utils.assessment import prose_hash, save_assessment, validate_axes
from libriscribe.narrative.graph_builder import chapter_source
from libriscribe.utils.llm_client import LLMClient
from libriscribe.utils.manuscript_integrity import validate_manuscript

from libriscribe.utils.structured_output import validated_generation, strict_json

logger = logging.getLogger(__name__)
QUALITY_AXES = ("cliche_density", "show_dont_tell_ratio", "dialogue_voice_consistency",
                "sentence_variety", "scene_function_clarity")

_QUALITY_PROMPT = """\
You are an expert literary editor. Analyse the chapter prose below across exactly 5 quality axes.
For each axis produce ONLY a JSON object with these exact fields:
  "name"              : the axis name (exactly as listed below)
  "score"             : float 0.0-1.0, where 1.0 = best possible
  "flagged_excerpts"  : list of up to 3 exact short quotes (<=40 words each) from the text that illustrate problems
  "recommendation"    : one actionable sentence

Axes to evaluate:
1. cliche_density - AI-obvious or overused phrases ("the air was thick with tension", "he let out a breath he didn't know he was holding", "her heart raced"). Score 1.0 = no cliches found.
2. show_dont_tell_ratio - direct statement of emotion vs. demonstrated through action/dialogue. "She was angry" = bad. "She slammed the door without looking back" = good. Score 1.0 = all shown.
3. dialogue_voice_consistency - does each character's dialogue match their established voice?{voice_section} Score 1.0 = all voices consistent.
4. sentence_variety - does the chapter vary sentence length and structure? Monotony = sequences of similarly structured sentences. Score 1.0 = high variety.
5. scene_function_clarity - does each scene clearly advance plot, character, or theme? Score 1.0 = all scenes earn their place.

If dialogue or voice evidence is absent, use 0.5 for dialogue_voice_consistency, an empty excerpt list, and state that evidence is insufficient. Score all five axes.
Return ONLY a JSON object with a single key "axes" whose value is a list of 5 axis objects in the order above. No other text.

Chapter {chapter_number} prose:
---
{prose}
---
"""

_VOICE_BLOCK = """
Character voice profiles:
{profiles}
"""


class QualityAxis(BaseModel):
    name: str
    score: float
    flagged_excerpts: list[str]
    recommendation: str


class QualityReport(BaseModel):
    chapter_number: int
    axes: list[QualityAxis]
    overall_score: float
    priority_fix: str
    status: str = "succeeded"
    source: str = ""
    content_sha256: str = ""


class ContentQualityAgent(Agent):
    """Measures prose quality across 5 axes for a single chapter."""

    def __init__(self, llm_client: LLMClient) -> None:
        super().__init__("ContentQualityAgent", llm_client)

    def execute(
        self,
        project_knowledge_base: ProjectKnowledgeBase,
        chapter_number: int,
        output_path: Optional[str] = None,
        *, original: bool = False,
    ) -> Optional[QualityReport]:
        """Score the preferred version, or explicitly score the original draft.

        Failed assessments have a status and no numeric score. The original
        assessment is separate from the report for the preferred manuscript.
        """
        if not project_knowledge_base.project_dir:
            self.logger.error("Quality assessment unverified: project_dir missing.")
            return None
        project_dir = Path(project_knowledge_base.project_dir)
        default = project_dir / (f"quality_chapter_{chapter_number}_original.json" if original
                                 else f"quality_chapter_{chapter_number}.json")
        paths = {default, Path(output_path)} if output_path else {default}
        source = ""
        digest = ""
        try:
            prose, source = self._read_source(project_dir, chapter_number, original)
            digest = prose_hash(prose)
            report = self._assess(prose, chapter_number, self._build_voice_section(project_knowledge_base, prose), project_knowledge_base)
            if self._read_source(project_dir, chapter_number, original)[1] != source:
                raise ValueError("Chapter changed during assessment")
            report.source = source
            data = report.model_dump()
        except Exception as exc:
            self.logger.warning("Quality assessment unverified for chapter %d: %s", chapter_number, exc)
            report = None
            data = {"status": "failed", "chapter_number": chapter_number,
                    "source": source, "content_sha256": digest, "error": str(exc)}
        for path in paths:
            save_assessment(path, data)
        return report

    @staticmethod
    def _read_source(project_dir: Path, number: int, original: bool) -> tuple[str, str]:
        if not original:
            return chapter_source(project_dir, number)
        path = project_dir / f"chapter_{number}.md"
        prose = path.read_text(encoding="utf-8")
        return prose, f"{path.name}:{prose_hash(prose)}"

    def score_prose(self, prose: str, scene_label: str = "scene", *,
                    pkb: ProjectKnowledgeBase | None = None) -> Optional[QualityReport]:
        """Score raw prose without writing files; None means unverified."""
        try:
            voice = self._build_voice_section(pkb, prose) if pkb else " No character voice data available."
            return self._assess(prose, scene_label, voice, pkb)
        except Exception as exc:
            self.logger.warning("Quality assessment unverified for %s: %s", scene_label, exc)
            return None

    def _assess(self, prose: str, label: int | str, voice_section: str, pkb: ProjectKnowledgeBase | None = None) -> QualityReport:
        if not prose.strip():
            raise ValueError("No prose to assess")
        validate_manuscript(prose)
        prompt = task_prompt("Score prose quality only", _QUALITY_PROMPT, pkb=pkb,
                             fields={"chapter_number": label}, generated={"voice_section": voice_section},
                             manuscript={"prose": prose})
        def validate(raw):
            items = validate_axes(strict_json(raw), QUALITY_AXES, "flagged_excerpts")
            for item in items:
                for excerpt in item["flagged_excerpts"]:
                    if len(excerpt.split()) > 40 or excerpt not in prose:
                        raise ValueError("Quality excerpt is not an exact short quotation from the prose")
            return items
        items = validated_generation(self.llm_client, prompt, validate, agent="content_quality",
                                     directory=pkb.project_dir if pkb else None, json_output=True, max_tokens=2000, temperature=0.7)
        axes = [QualityAxis(**item) for item in items]
        return QualityReport(chapter_number=label if isinstance(label, int) else 0,
                             axes=axes, overall_score=sum(a.score for a in axes) / len(axes),
                             priority_fix=min(axes, key=lambda a: a.score).recommendation,
                             content_sha256=prose_hash(prose))

    def _build_voice_section(
        self, project_knowledge_base: ProjectKnowledgeBase, prose: str
    ) -> str:
        profiles: list[str] = []
        for name, char in project_knowledge_base.characters.items():
            if not char.personality_traits:
                continue
            if name.lower() not in prose.lower():
                continue
            parts = [f"- {name}: personality={char.personality_traits}"]
            if char.background:
                parts.append(f"  background={char.background}")
            profiles.append("\n".join(parts))

        if not profiles:
            return " No character voice data available."
        return _VOICE_BLOCK.format(profiles="\n".join(profiles))
