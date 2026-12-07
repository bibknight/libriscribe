"""Pydantic models for the narrative graph: facts and the graph container."""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field


class NarrativeFact(BaseModel):
    fact_id: str
    entity: str
    entity_type: str
    predicate: str
    value: str
    chapter: int
    evidence_quote: str
    negated: bool = False

    @classmethod
    def make_id(cls, entity: str, predicate: str, value: str) -> str:
        raw = f"{entity}|{predicate}|{value}"
        return hashlib.sha1(raw.encode()).hexdigest()[:8]


class NarrativeGraph(BaseModel):
    project_name: str
    facts: list[NarrativeFact] = Field(default_factory=list)
    last_chapter_processed: int = 0
    chapter_sources: dict[int, str] = Field(default_factory=dict)
    extraction_failures: dict[int, str] = Field(default_factory=dict)

    def add_fact(self, fact: NarrativeFact) -> None:
        self.facts.append(fact)

    def get_facts_for_entity(self, entity: str) -> list[NarrativeFact]:
        return [f for f in self.facts if f.entity.lower() == entity.lower()]

    def get_active_facts(self, before_chapter: int | None = None) -> list[NarrativeFact]:
        """Resolve states chronologically; a later positive fact can re-establish a state."""
        active: dict[tuple[str, str, str, str], NarrativeFact] = {}
        for fact in sorted(self.facts, key=lambda f: f.chapter):
            if before_chapter is not None and fact.chapter >= before_chapter:
                continue
            key = tuple(v.strip().casefold() for v in
                        (fact.entity_type, fact.entity, fact.predicate, fact.value))
            if fact.negated:
                active.pop(key, None)
            else:
                active[key] = fact
        return list(active.values())

    def save(self, path: Path) -> None:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                             delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(self.model_dump_json(indent=4))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> NarrativeGraph:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    @classmethod
    def empty(cls, project_name: str) -> NarrativeGraph:
        return cls(project_name=project_name)
