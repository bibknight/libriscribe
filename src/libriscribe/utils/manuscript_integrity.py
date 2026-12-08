"""Conservative structural checks for prose returned by manuscript agents."""
import os
import re
import tempfile
from pathlib import Path
from typing import Callable


class ManuscriptIntegrityError(ValueError):
    """A manuscript candidate is unsafe to publish or save as prose."""


# Anchored to standalone headings/instructions rather than words in dialogue.
_META = re.compile(
    r"^\s*(?:#{1,6}\s*|[-*]\s+|\d+[.)]\s+)?(?:\*\*)?"
    r"(?:here(?:'s| is) (?:a |the )?thinking process|thinking process|"
    r"analysis of (?:the )?(?:request|original scene)|analyze (?:the )?(?:user )?request|"
    r"deconstruct and analyze|output format|style constraints|genre-specific author details|"
    r"world context|character profiles|problems to fix|strict constraints|original scene|"
    r"review and revision of chapter\b.*|chapter review\b.*|"
    r"internal consistency|plot holes|flow and transitions|tone consistency|"
    r"summary recommendation|reviewer feedback to address|input|constraints)"
    r"(?:\*\*)?\s*(?:\([^\n]*\)\s*)?(?::|$)", re.IGNORECASE | re.MULTILINE,
)
_PROMPT = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*\*)?(?:you are (?:a|an) (?:literary|style|expert|meticulous|creative)|"
    r"(?:important:\s*)?begin the scene with the title|please format any json output|"
    r"(?:here(?:'s| is) (?:the|my) (?:revised|rewritten|edited) (?:scene|chapter)\s*:)|"
    r"return the complete rewritten scene|fix only the flagged prose problems|"
    r"do not add new characters, locations, or events)\b", re.IGNORECASE | re.MULTILINE,
)
# Standalone meta-language seen in the live Benchmark 02A manuscript. Avoid
# matching ordinary quoted dialogue or isolated words such as "constraints".
_REASONING = re.compile(
    r"^[ \t]*(?:[-*]\s+|\d+[.)]\s+)?(?:\*\*)?(?:"
    r"the user (?:wants (?:me to (?:write|draft|edit|review)|a (?:scene|chapter))|asked me to (?:write|draft|edit|review))\b|the user wrote\s*:|"
    r"(?:key|strict) (?:constraints|requirements)\s*[:：]|"
    r"(?:scene|setting) details\s*[:：]|"
    r"(?:must|should) begin with (?:the )?title\s*:|"
    r"(?:opening )?title exactly\s*:|"
    r"return only (?:complete )?(?:manuscript prose|the revised chapter|the rewritten scene)\b|"
    r"complete manuscript prose only\b|"
    r"(?:let me|let's) (?:draft|write|think about the flow)(?: this)?[.!:]\s*$|"
    r"wait,? (?:there(?:'s| is) a discrepancy in the prompt|the user wrote|the chapter summary says)\b|"
    r"actually looking carefully\s*:|"
    r"so i should literally start with\b|"
    r"character profiles note says\b|"
    r"then the prose[.!]\s*$"
    r")", re.I | re.M,
)


def contains_reasoning(text: str) -> bool:
    """Detect known instruction/reasoning leakage, not ordinary review headings."""
    return bool(_REASONING.search(text) or re.search(
        r'^\s*(?:ASSIGNED TASK:|TASK INSTRUCTIONS:|<context kind="(?:author_requirements|task_parameters|generated_reference|manuscript|advisory_feedback)">)',
        text, re.I | re.M,
    ) or re.search(
        r"^[ \t]*(?:#{1,6}\s*)?(?:here(?:'s| is) (?:a |the )?thinking process|thinking process)\s*:",
        text, re.I | re.M,
    ) or re.search(r"(?i)</?(?:think|analysis|reasoning)(?:\s[^<>]*)?>", text))


_SCENE = re.compile(r"^\s*(?:#{1,6}\s+)?(?:\*\*)?Scene\s+(\d+)\s*:[^\n]*$", re.I | re.M)
_HEADING = re.compile(r"^\s*(?:#{1,6}\s+|\*\*)(?:Chapter|Scene)\s+\d+\b.*$", re.I)
_FENCE = re.compile(r"\A```(?:markdown|md|text)?[ \t]*\n(.*?)\n```[ \t]*\Z", re.S | re.I)


def scene_numbers(text: str) -> list[int]:
    return [int(match.group(1)) for match in _SCENE.finditer(text)]


def validate_manuscript(text: str, *, expected_scenes: list[int] | None = None,
                        scene_number: int | None = None) -> str:
    """Accept plain prose or one whole Markdown wrapper, never mixed commentary.

    This is a heuristic structural gate, not a literary or factual evaluation.
    """
    if not isinstance(text, str) or not text.strip():
        raise ManuscriptIntegrityError("empty manuscript response")
    text = text.strip().replace("\r\n", "\n")
    wrapper = _FENCE.fullmatch(text)
    if wrapper:
        text = wrapper.group(1).strip()
    if re.search(r"^\s*```", text, re.M):
        raise ManuscriptIntegrityError("unexpected or mixed code fences")
    if _META.search(text) or _PROMPT.search(text) or contains_reasoning(text):
        raise ManuscriptIntegrityError("prompt or editorial commentary detected")
    if re.search(r"\[Scene\s+\d+\s+content unavailable\]", text, re.I):
        raise ManuscriptIntegrityError("missing scene placeholder")
    if text.startswith(("{", "[")) and re.match(r"^\s*[\[{]\s*(?:[\]{\"]|$)", text):
        raise ManuscriptIntegrityError("structured data instead of prose")
    numbers = scene_numbers(text)
    if scene_number is not None and numbers and numbers != [scene_number]:
        raise ManuscriptIntegrityError("unexpected scene headings")
    if expected_scenes and numbers != expected_scenes:
        raise ManuscriptIntegrityError("missing, duplicated, or reordered scene headings")
    body = [line for line in text.splitlines() if line.strip() and not _HEADING.match(line)
            and not _SCENE.fullmatch(line) and not re.fullmatch(r"\s*[-*_#]+\s*", line)]
    if not body:
        raise ManuscriptIntegrityError("no manuscript body")
    if expected_scenes or numbers:
        matches = list(_SCENE.finditer(text))
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            if not text[match.end():end].strip(" \t\n\r*-_#"):
                raise ManuscriptIntegrityError("scene heading without a body")
    return text


def generate_manuscript(generate: Callable[..., str], prompt: str, *,
                        expected_scenes: list[int] | None = None,
                        scene_number: int | None = None, diagnostic_dir=None,
                        diagnostic_agent: str = "manuscript", diagnostic_client=None, **kwargs) -> str:
    """Retry one rejected response; do not pass the rejected material downstream."""
    instruction = "\n\nReturn only complete manuscript prose, with required headings. No analysis, prompts, summaries, or editorial commentary."
    for attempt in range(2):
        response = generate(prompt + instruction, **kwargs)
        try:
            if isinstance(response, str) and prompt.strip() and (
                response.strip() == prompt.strip()
                or (len(prompt.strip()) >= 200 and prompt.strip() in response)
            ):
                raise ManuscriptIntegrityError("input prompt echoed in response")
            return validate_manuscript(response, expected_scenes=expected_scenes, scene_number=scene_number)
        except ManuscriptIntegrityError as exc:
            if diagnostic_dir:
                from libriscribe.utils.structured_output import record_rejection
                record_rejection(diagnostic_dir, diagnostic_agent, attempt + 1, response, exc, diagnostic_client)
            if attempt:
                raise
            instruction += f"\nPrevious response rejected: {exc}. Regenerate the complete prose."
    raise AssertionError("unreachable")


def save_manuscript(path: str | Path, text: str) -> None:
    """Validate before atomically replacing the destination; surface write errors."""
    text = validate_manuscript(text)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text + "\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
