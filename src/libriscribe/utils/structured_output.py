"""Bounded semantic validation and local, project-scoped rejection diagnostics."""
from __future__ import annotations

import logging
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from libriscribe.utils.assessment import save_assessment
from libriscribe.utils.manuscript_integrity import contains_reasoning, ManuscriptIntegrityError

logger = logging.getLogger(__name__)
REVIEW_SECTIONS = ('Internal Consistency', 'Clarity', 'Plot Holes', 'Redundancy',
                   'Flow and Transitions', 'Engagement', 'Tone Consistency')


def record_rejection(directory, agent, attempt, raw, error, client):
    """Keep rejected candidate text local. It may contain echoed confidential input."""
    if not directory:
        return
    try:
        folder = Path(directory) / '.diagnostics'
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        metadata = getattr(client, 'last_response_metadata', None)
        provider_rejected = getattr(client, 'last_rejected_response', None)
        if (not isinstance(raw, str) or not raw.strip()) and isinstance(provider_rejected, str):
            raw = provider_rejected
        data = {'agent': agent, 'attempt': attempt, 'status': 'rejected',
                'timestamp': datetime.now(timezone.utc).isoformat(),
                'error': str(error), 'response': raw if isinstance(raw, str) else None,
                'provider_failure': getattr(client, 'last_failure_type', None) if isinstance(getattr(client, 'last_failure_type', None), str) else None,
                'model_metadata': metadata if isinstance(metadata, dict) else {},
                'requested_model': getattr(client, 'model', None) if isinstance(getattr(client, 'model', None), str) else None}
        save_assessment(folder / f'{uuid4().hex}.json', data)
    except Exception:
        logger.warning('Could not save rejected response diagnostic for %s', agent, exc_info=True)


def validated_generation(client, prompt, validator, *, agent, directory=None, json_output=False,
                         max_tokens=2000, temperature=0.5):
    """Regenerate once from original evidence; never promote rejected text to instructions."""
    generate = client.generate_content_with_json_repair if json_output else client.generate_content
    for attempt in (1, 2):
        raw = None
        try:
            raw = generate(prompt, max_tokens=max_tokens, temperature=temperature)
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError('Empty structured response')
            if contains_reasoning(raw):
                raise ManuscriptIntegrityError('Reasoning in structured response')
            return validator(raw)
        except ValueError as exc:
            record_rejection(directory, agent, attempt, raw, exc, client)
            logger.warning('%s rejected candidate %d: %s', agent, attempt, exc)
            if attempt == 2:
                raise
            # Error text can originate from untrusted content; do not interpolate it.
            prompt = prompt + '\nPrevious response failed validation. Regenerate the complete requested output from the original evidence, following every field, numbering and format requirement. Do not add commentary.'


def strict_json(raw):
    """Accept a single JSON object/array, or one complete JSON fence. Reject duplicate keys."""
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\n(.*?)\n```[ \t]*", text, re.I | re.S)
    if fenced:
        text = fenced[1]
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    def invalid_constant(value):
        raise ValueError("Nonfinite JSON number")
    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid_constant)


def parse_questions(raw):
    obj = strict_json(raw)
    if not isinstance(obj, dict) or not 5 <= len(obj) <= 7 or set(obj) != {f'q{i}' for i in range(1, len(obj)+1)}:
        raise ValueError('Expected 5-7 sequential question IDs')
    questions = [obj[f'q{i}'] for i in range(1, len(obj)+1)]
    if any(not isinstance(q, str) or not q.strip().endswith('?') or '\n' in q.strip() for q in questions):
        raise ValueError('Each question must be a nonempty question string')
    if len({q.strip().casefold() for q in questions}) != len(questions):
        raise ValueError('Duplicate questions')
    return {f'q{i}': q.strip() for i, q in enumerate(questions, 1)}


def validate_review(raw):
    if contains_reasoning(raw):
        raise ManuscriptIntegrityError('Reasoning in review')
    pattern = r'^##[ \t]+(?:\d+\.[ \t]*)?([^\n]+?)[ \t]*$'
    headers = list(re.finditer(pattern, raw, re.M))
    if (not headers or raw[:headers[0].start()].strip()
            or len(re.findall(r"^#{1,6}[ \t]+", raw, re.M)) != len(headers)):
        raise ManuscriptIntegrityError("Unexpected text or headings outside review sections")
    names = [m.group(1).strip('* ').rstrip(':').casefold() for m in headers]
    if names != [s.casefold() for s in REVIEW_SECTIONS] or re.search(r'^\s*(?:#{1,6}\s+|\*\*)?Scene\s+\d+\s*:', raw, re.I | re.M):
        raise ManuscriptIntegrityError('Expected all seven ordered review sections')
    for i, header in enumerate(headers):
        body = raw[header.end():headers[i+1].start() if i+1 < len(headers) else len(raw)].strip()
        if not body or body.strip('* .').casefold() in {'issues found', 'n/a', 'todo', '[findings]'}:
            raise ManuscriptIntegrityError('Review section missing findings')
    return raw


def parse_scenes(raw):
    """Parse exactly 3-6 numbered scene blocks with five explicit fields."""
    header = re.compile(r'^\s*(?:#{1,6}\s+)?(?:\*\*)?Scene\s+(\d+)\s*:\s*(?:\*\*)?\s*$', re.I)
    field = re.compile(r'^\s*[-*]\s+(?:\*\*)?(Summary|Characters|Setting|Goal|Emotional Beat)(?:\*\*)?\s*:\s*(?:\*\*)?\s*(.+?)\s*$', re.I)
    scenes = []
    current = None
    for line in raw.splitlines():
        if not line.strip():
            continue
        match = header.fullmatch(line)
        if match:
            number = int(match[1])
            if number != len(scenes)+1:
                raise ValueError('Scene numbers must be consecutive and ordered')
            current = {'scene_number': number}
            scenes.append(current)
            continue
        match = field.fullmatch(line)
        if not match or current is None:
            raise ValueError('Unexpected scene outline line')
        key = match[1].lower().replace(' ', '_')
        value = match[2].strip()
        if key in current or not value.strip("* ") or value.startswith('['):
            raise ValueError('Missing, duplicate or placeholder scene field')
        current[key] = [x.strip() for x in value.split(',') if x.strip()] if key == 'characters' else value
    required = {'scene_number', 'summary', 'characters', 'setting', 'goal', 'emotional_beat'}
    if not 3 <= len(scenes) <= 6 or any(set(s) != required or not s['characters'] for s in scenes):
        raise ValueError('Expected 3-6 complete scenes')
    return scenes


def parse_chapters(raw, maximum, exact=False):
    pattern = re.compile(r'^##[ \t]+Chapter[ \t]+(\d+)[ \t]*:[ \t]*(\S[^\n]*?)[ \t]*$', re.M | re.I)
    headers = list(pattern.finditer(raw))
    if not 1 <= len(headers) <= maximum or (exact and len(headers) != maximum):
        raise ValueError('Incorrect chapter count')
    if [int(m[1]) for m in headers] != list(range(1, len(headers)+1)):
        raise ValueError('Chapter numbers must be consecutive and ordered')
    # Reject malformed/extra chapter headings that the strict matcher did not consume.
    if len(re.findall(r'^\s*(?:#{1,6}\s+|\*\*)?Chapter\s+\d+\b[^\n]*$', raw, re.M | re.I)) != len(headers):
        raise ValueError('Unexpected chapter heading format')
    result = []
    for i, m in enumerate(headers):
        if m[2].startswith("["):
            raise ValueError("Placeholder chapter title")
        body = raw[m.end():headers[i+1].start() if i+1 < len(headers) else len(raw)]
        summary = re.search(r'^###\s+Summary\s*\n(.*?)(?=^###\s|\Z)', body, re.M | re.S | re.I)
        events = re.search(r'^###\s+Key Events\s*\n(.*?)(?=^###\s|\Z)', body, re.M | re.S | re.I)
        sections = re.findall(r"^###[ \t]+([^\n]+)", body, re.M)
        if [x.strip().casefold() for x in sections] != ["summary", "key events"]:
            raise ValueError("Expected one Summary and one Key Events section per chapter")
        if not summary or not summary[1].strip() or summary[1].strip().startswith("[") or not events or not re.search(r'^\s*[-*]\s+\S', events[1], re.M):
            raise ValueError('Missing chapter summary or key events')
        result.append({'chapter_number': int(m[1]), 'title': m[2], 'summary': summary[1].strip()})
    return result
