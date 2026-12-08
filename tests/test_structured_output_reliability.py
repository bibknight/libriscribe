"""Regression cases for incomplete plans, review contamination and provider truncation."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from libriscribe.agents.content_quality import ContentQualityAgent, QUALITY_AXES
from libriscribe.agents.content_reviewer import ContentReviewerAgent
from libriscribe.agents.outliner import OutlinerAgent
from libriscribe.knowledge_base import ProjectKnowledgeBase, Chapter
from libriscribe.utils.agent_context import task_prompt, ScopedPrompt
from libriscribe.utils.llm_client import LLMClient, RecoverableLLMError
from libriscribe.utils.manuscript_integrity import generate_manuscript, ManuscriptIntegrityError
from libriscribe.utils.model_routing import ModelRoute
from libriscribe.utils.structured_output import (
    REVIEW_SECTIONS, parse_chapters, parse_questions, parse_scenes, strict_json,
    validate_review, validated_generation,
)

REVIEW = '\n\n'.join(f'## {s}\nNo issues found.' for s in REVIEW_SECTIONS)
PROSE = '**Scene 1: Arrival**\n\nMercer stood in the rain.'


def scene(n):
    return f'Scene {n}:\n* Summary: Mercer arrives.\n* Characters: Mercer, Shaw\n* Setting: Hospital\n* Goal: Investigate\n* Emotional Beat: Unease'


def chapter(n):
    return f'## Chapter {n}: Arrival {n}\n### Summary\nMercer investigates.\n### Key Events\n- Arrival\n- Discovery'


SCENES = '\n\n'.join(scene(n) for n in range(1, 4))
CHAPTERS = '\n\n'.join(chapter(n) for n in range(1, 3))
QUESTIONS = {f'q{i}': f'What happens in part {i}?' for i in range(1, 6)}


def diagnostics(path):
    return [json.loads(f.read_text(encoding='utf-8')) for f in (path / '.diagnostics').glob('*.json')]


def test_questions_and_strict_json():
    assert parse_questions(json.dumps(QUESTIONS)) == QUESTIONS
    assert parse_questions('```json\n' + json.dumps(QUESTIONS) + '\n```') == QUESTIONS


@pytest.mark.parametrize('raw', [
    '{}', '{"q1":"One?","q2":"Two?"}',
    json.dumps({**QUESTIONS, 'q5': 'Statement.'}),
    json.dumps({**QUESTIONS, 'q5': QUESTIONS['q1']}),
    json.dumps({**QUESTIONS, 'q5': ['Question?']}),
    json.dumps({**QUESTIONS, 'q7': 'Missing q6?'}),
    json.dumps(QUESTIONS)[:-1] + ',"q1":"Duplicate?"}',
    'Preface\n```json\n' + json.dumps(QUESTIONS) + '\n```',
])
def test_invalid_questions(raw):
    with pytest.raises(ValueError):
        parse_questions(raw)


def test_strict_json_rejects_nan():
    with pytest.raises(ValueError):
        strict_json('{"score":NaN}')


def test_complete_scene_outline():
    result = parse_scenes(SCENES)
    assert [s['scene_number'] for s in result] == [1, 2, 3]
    assert result[0]['characters'] == ['Mercer', 'Shaw']


@pytest.mark.parametrize('raw', [
    scene(1) + '\n' + scene(3) + '\n' + scene(2),
    scene(1) + '\n' + scene(1) + '\n' + scene(3),
    scene(1) + '\n' + scene(2),
    '\n'.join(scene(n) for n in range(1, 8)),
    SCENES.replace('* Goal: Investigate', ''),
    SCENES.replace('* Goal: Investigate', '* Goal: Investigate\n* Goal: Again'),
    SCENES.replace('* Goal: Investigate', '* Goal: [Goal]'),
    SCENES + '\nAdditional commentary',
])
def test_invalid_scene_outline(raw):
    with pytest.raises(ValueError):
        parse_scenes(raw)


def test_complete_chapters():
    assert [c['chapter_number'] for c in parse_chapters(CHAPTERS, 2, exact=True)] == [1, 2]


@pytest.mark.parametrize('raw', [
    chapter(2) + '\n' + chapter(1), chapter(1) + '\n' + chapter(1),
    chapter(1), CHAPTERS + '\n' + chapter(3),
    CHAPTERS.replace('### Summary', '### Other'),
    CHAPTERS.replace('### Key Events', '### Summary'),
    CHAPTERS.replace('Mercer investigates.', '[Summary]'),
    CHAPTERS.replace('## Chapter 2: Arrival 2', '## Chapter 2:'),
])
def test_invalid_chapter_outline(raw):
    with pytest.raises(ValueError):
        parse_chapters(raw, 2, exact=True)


def test_valid_review():
    assert validate_review(REVIEW) == REVIEW


@pytest.mark.parametrize('raw', [
    REVIEW.replace('## Clarity\nNo issues found.', ''),
    REVIEW.replace('## Clarity', '## Internal Consistency'),
    REVIEW.replace('## Clarity\nNo issues found.', '## Clarity\n'),
    'Here is a review.\n' + REVIEW,
    REVIEW + '\nThe user wants me to write Scene 2.',
    REVIEW + '\n**Scene 2: Return**\nProse.',
    REVIEW.replace('## Clarity', '### Clarity'),
])
def test_invalid_reviews(raw):
    with pytest.raises(ManuscriptIntegrityError):
        validate_review(raw)


def test_retry_and_diagnostics_preserve_scoped_prompt(tmp_path):
    client = Mock()
    client.model = 'auto'
    client.last_response_metadata = {'reported_model': 'actual-model', 'finish_reason': 'stop'}
    client.generate_content.side_effect = ['The user wants me to write Scene 2.', REVIEW]
    prompt = task_prompt('Review', 'Review prose.', manuscript={'prose': PROSE})
    assert validated_generation(client, prompt, validate_review, agent='review', directory=tmp_path) == REVIEW
    retry = client.generate_content.call_args.args[0]
    assert isinstance(retry, ScopedPrompt) and retry.user_content == prompt.user_content
    assert 'The user wants' not in retry.system_instruction
    records = diagnostics(tmp_path)
    assert len(records) == 1 and records[0]['attempt'] == 1
    assert records[0]['requested_model'] == 'auto'
    assert records[0]['model_metadata']['reported_model'] == 'actual-model'
    assert records[0]['response'].startswith('The user wants')
    assert not list(tmp_path.glob('*.md'))


def test_reviewer_rejects_two_bad_candidates(tmp_path):
    draft = tmp_path / 'chapter_1.md'
    draft.write_text(PROSE, encoding='utf-8')
    client = Mock()
    client.generate_content.return_value = '## Clarity\nNo issues found.'
    with pytest.raises(ManuscriptIntegrityError):
        ContentReviewerAgent(client).execute(str(draft))
    assert client.generate_content.call_count == 2
    assert len(diagnostics(tmp_path)) == 2
    assert draft.read_text(encoding='utf-8') == PROSE


def test_quality_schema_retry(tmp_path):
    client = Mock()
    good = {'axes': [dict(name=n, score=.7, recommendation='Improve precision.', flagged_excerpts=[]) for n in QUALITY_AXES]}
    client.generate_content_with_json_repair.side_effect = ['{}', json.dumps(good)]
    kb = ProjectKnowledgeBase(project_name='test', project_dir=tmp_path)
    result = ContentQualityAgent(client).score_prose(PROSE, pkb=kb)
    assert result is not None and result.overall_score == pytest.approx(.7)
    assert client.generate_content_with_json_repair.call_count == 2
    assert len(diagnostics(tmp_path)) == 1


def test_manuscript_diagnostic_on_rejection(tmp_path):
    client = Mock()
    client.generate_content.side_effect = ['The user wants me to write Scene 2.', PROSE]
    assert generate_manuscript(client.generate_content, 'Write', expected_scenes=[1],
                               diagnostic_dir=tmp_path, diagnostic_agent='scene_writer', diagnostic_client=client) == PROSE
    records = diagnostics(tmp_path)
    assert len(records) == 1 and records[0]['agent'] == 'scene_writer'


def test_outline_failure_preserves_existing_plan(tmp_path):
    kb = ProjectKnowledgeBase(project_name='test', project_dir=tmp_path, book_length='Short Story')
    kb.add_chapter(Chapter(chapter_number=1, title='Old'))
    (tmp_path / 'outline.md').write_text('Old outline', encoding='utf-8')
    client = Mock()
    client.generate_content.side_effect = [CHAPTERS, SCENES, 'Scene 1:', 'Scene 1:']
    with pytest.raises(ValueError):
        OutlinerAgent(client).execute(kb)
    assert kb.chapters[1].title == 'Old'
    assert (tmp_path / 'outline.md').read_text() == 'Old outline'
    assert not (tmp_path / 'scenes.json').exists()
    assert len(diagnostics(tmp_path)) == 2


def test_outline_success_writes_validated_plan(tmp_path):
    kb = ProjectKnowledgeBase(project_name='test', project_dir=tmp_path, book_length='Short Story')
    client = Mock()
    client.generate_content.side_effect = [CHAPTERS, SCENES, SCENES]
    OutlinerAgent(client).execute(kb)
    assert list(kb.chapters) == [1, 2]
    assert len(kb.chapters[2].scenes) == 3
    assert len(json.loads((tmp_path / 'scenes.json').read_text())['2']) == 3
    assert (tmp_path / 'outline.md').read_text() == CHAPTERS


@pytest.mark.parametrize('reason', ['length', 'max_tokens', 'MAX_TOKENS', 'max_output_tokens', SimpleNamespace(name='MAX_TOKENS')])
def test_reported_truncation_rejected(reason):
    client = object.__new__(LLMClient)
    with pytest.raises(RecoverableLLMError) as exc:
        client._validated_provider_text('openrouter', 'auto', 'actual-model', reason, PROSE)
    assert exc.value.failure_type == 'truncated_response'
    assert client.last_rejected_response == PROSE
    assert client.last_response_metadata['reported_model'] == 'actual-model'


def test_openrouter_finish_metadata_wired_to_actual_adapter():
    class FakeOpenAI:
        pass
    fake = FakeOpenAI()
    fake.chat = SimpleNamespace(completions=SimpleNamespace(create=Mock(return_value=SimpleNamespace(
        model='actual-model', choices=[SimpleNamespace(finish_reason='length', message=SimpleNamespace(content=PROSE))]))))
    client = object.__new__(LLMClient)
    client._get_client_for_provider = Mock(return_value=fake)
    client._log_usage = Mock()
    with patch('libriscribe.utils.llm_client._require_provider_dependency', return_value=SimpleNamespace(OpenAI=FakeOpenAI)):
        with pytest.raises(RecoverableLLMError, match='token-limit'):
            client._generate_once(ModelRoute('openrouter', 'auto'), 'Write', 100, .5)
    assert client.last_response_metadata['finish_reason'] == 'length'


def test_missing_metadata_does_not_create_a_false_truncation_error():
    client = object.__new__(LLMClient)
    assert client._validated_provider_text('openrouter', 'auto', None, None, PROSE) == PROSE
    assert client.last_response_metadata['reported_model'] is None


def test_terminal_provider_rejection_kept_in_diagnostic(tmp_path):
    client = Mock()
    client.generate_content.return_value = ''
    client.last_rejected_response = PROSE
    client.last_failure_type = 'truncated_response'
    client.last_response_metadata = {'finish_reason': 'length'}
    with pytest.raises(ValueError):
        validated_generation(client, 'Review', validate_review, agent='review', directory=tmp_path)
    records = diagnostics(tmp_path)
    assert len(records) == 2 and all(r['response'] == PROSE for r in records)
    assert all(r['provider_failure'] == 'truncated_response' for r in records)
