"""Extracts narrative facts from chapter prose and maintains the persistent narrative graph."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictBool, StrictStr

from libriscribe.utils.agent_context import task_prompt
from libriscribe.knowledge_base import ProjectKnowledgeBase
from libriscribe.narrative.models import NarrativeFact, NarrativeGraph
from libriscribe.utils.file_utils import extract_json_from_markdown
from libriscribe.utils.llm_client import LLMClient
from libriscribe.utils.manuscript_integrity import validate_manuscript

logger = logging.getLogger(__name__)

_EXTRACT_PROMPT = """\
You are a narrative continuity analyst. Given the chapter prose below, extract every \
fact that could affect future chapters: character states (alive/dead/injured/recovered), \
knowledge gained or lost, relationship changes, object status changes, location states, \
and significant events with lasting consequences.

Do NOT extract plot events that have no future implication.

For each fact produce a JSON object with these exact fields:
  "entity"        : string — the character, object, or location this fact is about
  "entity_type"   : one of "character", "object", "location", "event"
  "predicate"     : short verb phrase, e.g. "is_dead", "knows", "is_injured", "is_located_at", "relationship_with"
  "value"         : concise description of the state, e.g. "injured left arm", "Kael is a traitor"
  "evidence_quote": an exact short quote (<=60 words) from the prose that establishes this fact
  "negated"       : boolean — true ONLY if this fact CANCELS a prior state \
(e.g. "recovered from injury" negates a prior injury fact)

List facts in narrative event order. Use the same entity name consistently. For a cancellation, repeat the exact predicate and value of the cancelled state. Do not treat rumors, hypotheses, dreams, or unconfirmed dialogue as established events.
Return ONLY a JSON array of these objects, with no other text.

Chapter {chapter_number} prose:
---
{prose}
---
"""


class NarrativeExtractionError(RuntimeError):
    """Required extraction did not complete; existing facts are not verified."""


class ExtractedFact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entity: StrictStr
    entity_type: Literal["character", "object", "location", "event"]
    predicate: StrictStr
    value: StrictStr
    evidence_quote: StrictStr
    negated: StrictBool


def chapter_source(project_dir: Path, chapter_number: int) -> tuple[str, str]:
    """Read the same preferred chapter version as the manuscript exporter."""
    original = project_dir / f"chapter_{chapter_number}.md"
    revised = project_dir / f"chapter_{chapter_number}_revised.md"
    path = revised if revised.exists() else original
    path.resolve(strict=True).relative_to(project_dir.resolve())
    prose = path.read_text(encoding="utf-8")
    # Include original content in provenance so regenerating a draft invalidates
    # its previous revision's extraction even when that revision still exists.
    if original.is_file():
        original.resolve(strict=True).relative_to(project_dir.resolve())
    original_hash = hashlib.sha256(original.read_bytes()).hexdigest() if original.is_file() else "missing"
    digest = hashlib.sha256(prose.encode("utf-8")).hexdigest()
    return prose, f"{path.name}:{digest}:{original_hash}"


def verified_graph(graph: NarrativeGraph, project_dir: Path, through_chapter: int) -> tuple[NarrativeGraph, list[int]]:
    """Exclude unverified/stale facts, including facts in legacy unversioned graphs."""
    verified = set()
    missing = []
    for number in range(1, through_chapter + 1):
        try:
            _, source = chapter_source(project_dir, number)
            valid = (graph.chapter_sources.get(number) == source
                     and number not in graph.extraction_failures)
        except (OSError, ValueError):
            valid = False
        if valid:
            verified.add(number)
        else:
            missing.append(number)
    snapshot = graph.model_copy(update={"facts": [f for f in graph.facts if f.chapter == 0 or f.chapter in verified]})
    return snapshot, missing


class NarrativeGraphBuilder:
    """Replace a chapter's facts only after the whole response validates."""

    def __init__(self, llm_client: LLMClient, project_dir: Path,
                 project_knowledge_base: ProjectKnowledgeBase) -> None:
        self.llm_client = llm_client
        self.project_dir = project_dir
        self.project_knowledge_base = project_knowledge_base
        self.logger = logging.getLogger(self.__class__.__name__)
        self._graph_path = project_dir / "narrative_graph.json"

    def _load_graph(self) -> NarrativeGraph:
        if self._graph_path.exists():
            graph = NarrativeGraph.load(self._graph_path)
            if graph.project_name != self.project_knowledge_base.project_name:
                raise NarrativeExtractionError("Narrative graph belongs to another project.")
            return graph
        return NarrativeGraph.empty(self.project_knowledge_base.project_name)

    def extract_from_chapter(self, chapter_number: int) -> list[NarrativeFact]:
        """Return a verified list (possibly empty), or raise; never silently skip."""
        try:
            graph = self._load_graph()
        except Exception as exc:
            raise NarrativeExtractionError("Existing graph unreadable; not overwritten.") from exc
        try:
            prose, source = chapter_source(self.project_dir, chapter_number)
            validate_manuscript(prose)
            raw = self.llm_client.generate_content_with_json_repair(
                task_prompt("Extract established narrative facts only", _EXTRACT_PROMPT,
                            pkb=self.project_knowledge_base, fields={"chapter_number": chapter_number},
                            manuscript={"prose": prose}), max_tokens=8000)
            parsed = extract_json_from_markdown(raw) if isinstance(raw, str) else None
            if not isinstance(parsed, list):
                raise ValueError("Expected a JSON array of narrative facts.")
            facts = []
            last_state = {}
            normalized_prose = " ".join(prose.split())
            for item in parsed:
                data = ExtractedFact.model_validate(item).model_dump()
                for key in ("entity", "predicate", "value", "evidence_quote"):
                    data[key] = data[key].strip()
                    if not data[key]:
                        raise ValueError(f"Empty narrative fact field: {key}")
                quote = " ".join(data["evidence_quote"].split())
                if len(quote.split()) > 60 or quote not in normalized_prose:
                    raise ValueError("Evidence quote missing from chapter or exceeds 60 words.")
                key = tuple(data[k].casefold() for k in ("entity_type", "entity", "predicate", "value"))
                if last_state.get(key) == data["negated"]:
                    continue
                last_state[key] = data["negated"]
                fact_id = hashlib.sha256(repr((chapter_number, key, len(facts))).encode()).hexdigest()[:24]
                facts.append(NarrativeFact(fact_id=fact_id, chapter=chapter_number, **data))
            if chapter_source(self.project_dir, chapter_number)[1] != source:
                raise ValueError("Chapter changed during extraction.")
            updated = graph.model_copy(deep=True)
            updated.facts = sorted([f for f in graph.facts if f.chapter != chapter_number] + facts,
                                   key=lambda f: f.chapter)
            updated.chapter_sources[chapter_number] = source
            updated.extraction_failures.pop(chapter_number, None)
            updated.last_chapter_processed = max(updated.chapter_sources, default=0)
            updated.save(self._graph_path)
        except Exception as exc:
            # Keep the previous facts and source fingerprints; record that this
            # attempt failed, so old facts cannot pass a current verification.
            graph.extraction_failures[chapter_number] = type(exc).__name__
            try:
                graph.save(self._graph_path)
            except OSError:
                self.logger.exception("Could not record narrative extraction failure.")
            raise NarrativeExtractionError(f"Chapter {chapter_number} narrative extraction failed: {type(exc).__name__}.") from exc
        self.logger.info("Narrative graph updated: %d verified facts from chapter %d.", len(facts), chapter_number)
        return facts
