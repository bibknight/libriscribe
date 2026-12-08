from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from libriscribe.agents.content_reviewer import ContentReviewerAgent
from libriscribe.agents.editor import EditorAgent
from libriscribe.agents.style_editor import StyleEditorAgent
from libriscribe.knowledge_base import ProjectKnowledgeBase
from libriscribe.utils.llm_client import LLMClient, RecoverableLLMError, _final_text
from libriscribe.utils.manuscript_integrity import (
    ManuscriptIntegrityError, generate_manuscript, validate_manuscript, scene_numbers,
)
from libriscribe.utils.model_routing import ModelRoute

FIXTURE = Path(__file__).parent / 'fixtures' / 'benchmark_02a_contaminated_chapter.md'
PROSE = '**Scene 1: Arrival**\n\nMercer stood in the rain.'


def test_actual_benchmark_chapter_rejected_despite_correct_headings():
    text = FIXTURE.read_text(encoding='utf-8')
    assert scene_numbers(text) == [1, 2, 3, 4, 5]
    with pytest.raises(ManuscriptIntegrityError, match='commentary'):
        validate_manuscript(text, expected_scenes=[1, 2, 3, 4, 5])


@pytest.mark.parametrize('leak', [
    'The user wants me to write Scene 2 of 5.',
    'Key constraints:', 'Key requirements:', 'Scene details:',
    'Must begin with title: **Scene 2: Arrival**',
    'Return only complete manuscript prose, no analysis/commentary.',
    'Let me draft this.', "Let's draft.", "Let's think about the flow:",
    '- Complete manuscript prose only, no analysis/commentary',
    "Wait, there's a discrepancy in the prompt.",
    'Character profiles note says protagonist is Mercer.',
    'Opening title exactly: **Scene 4: Arrival**',
    'Then the prose.',
])
def test_embedded_contamination_rejected(leak):
    with pytest.raises(ManuscriptIntegrityError):
        validate_manuscript(PROSE + '\n\n' + leak + '\n\nHe turned away.')


@pytest.mark.parametrize('text', [
    '“The user wants me to write a letter,” he said.',
    '“Let me draft this.” She reached for a pencil.',
    'The constraints of his position were obvious.',
    'He examined the scene details before leaving.',
    '“Return only the original documents,” the lawyer said.',
])
def test_ordinary_prose_preserved(text):
    assert validate_manuscript(PROSE + '\n\n' + text).endswith(text)


def test_retry_with_actual_contamination_does_not_reinject_it():
    bad = FIXTURE.read_text(encoding='utf-8')
    generate = Mock(side_effect=[bad, PROSE])
    assert generate_manuscript(generate, 'Write Scene 1.', expected_scenes=[1]) == PROSE
    assert 'The user wants' not in generate.call_args.args[0]


def test_typed_blocks_exclude_reasoning_and_tools():
    blocks = [SimpleNamespace(type='thinking', thinking='private'),
              {'type': 'reasoning', 'text': 'not final'},
              {'type': 'text', 'text': 'First.'},
              {'type': 'tool_use', 'text': 'not prose'},
              SimpleNamespace(type='output_text', text='Second.')]
    assert _final_text(blocks) == 'First.\nSecond.'


def test_reasoning_only_returns_empty():
    assert _final_text([{'type': 'thinking', 'text': 'not final'}]) == ''


@pytest.mark.parametrize('value', ['<think>draft</think>\nProse.', '<reasoning>draft', 'Prose.\n</analysis>'])
def test_tagged_reasoning_rejected(value):
    with pytest.raises(RecoverableLLMError) as exc:
        _final_text(value)
    assert exc.value.failure_type == 'reasoning_contamination'


def test_openrouter_separate_reasoning_is_not_returned():
    class FakeOpenAI:
        pass
    client = object.__new__(LLMClient)
    provider = FakeOpenAI()
    msg = SimpleNamespace(content=PROSE, reasoning_content='not prose', reasoning='not prose')
    provider.chat = SimpleNamespace(completions=SimpleNamespace(create=Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=msg)]))))
    client._get_client_for_provider = Mock(return_value=provider)
    client._log_usage = Mock()
    with patch('libriscribe.utils.llm_client._require_provider_dependency', return_value=SimpleNamespace(OpenAI=FakeOpenAI)):
        assert client._generate_once(ModelRoute('openrouter','auto'), 'write', 100, .7) == PROSE


@pytest.mark.parametrize('agent_class', [ContentReviewerAgent, EditorAgent, StyleEditorAgent])
def test_existing_contaminated_draft_blocked_before_inference(tmp_path, agent_class):
    draft = tmp_path / 'chapter_1.md'
    draft.write_bytes(FIXTURE.read_bytes())
    llm = Mock()
    kb = ProjectKnowledgeBase(project_name='test', title='Test')
    kb.project_dir = tmp_path
    agent = agent_class(llm)
    with pytest.raises(ManuscriptIntegrityError):
        if agent_class is ContentReviewerAgent:
            agent.execute(str(draft), kb)
        else:
            agent.execute(kb, 1)
    llm.generate_content.assert_not_called()
    assert draft.read_bytes() == FIXTURE.read_bytes()


def test_review_reasoning_rejected(tmp_path):
    draft = tmp_path / 'chapter_1.md'
    draft.write_text(PROSE, encoding='utf-8')
    llm = Mock()
    llm.generate_content.return_value = "Here's a thinking process:\nThe user wants me to write Scene 4."
    with pytest.raises(ManuscriptIntegrityError):
        ContentReviewerAgent(llm).execute(str(draft))


def test_legitimate_review_headings_allowed(tmp_path):
    draft = tmp_path / 'chapter_1.md'
    draft.write_text(PROSE, encoding='utf-8')
    llm = Mock()
    from libriscribe.utils.structured_output import REVIEW_SECTIONS
    review = '\n'.join(f'## {section}\nNo issues found.' for section in REVIEW_SECTIONS)
    llm.generate_content.return_value = review
    assert ContentReviewerAgent(llm).execute(str(draft)) == {'review': review}


def test_saved_contaminated_draft_cannot_resume_review(tmp_path):
    from libriscribe.agents.project_manager import ProjectManagerAgent
    from libriscribe.utils.project_status import get_stage_status, update_stage_status
    manager = ProjectManagerAgent()
    manager.project_dir = tmp_path
    manager.project_knowledge_base = ProjectKnowledgeBase(project_name='Test', title='Test', num_chapters=2)
    manager.project_knowledge_base.project_dir = tmp_path
    draft = tmp_path / 'chapter_1.md'
    draft.write_bytes(FIXTURE.read_bytes())
    update_stage_status(tmp_path, 'chapters', 'failed', review_pending=[1])
    with patch.object(manager, 'write_chapter') as write, patch.object(manager, '_review_written_chapter') as review:
        with pytest.raises(ManuscriptIntegrityError):
            manager.write_and_review_chapter(1)
        write.assert_not_called()
        review.assert_not_called()
    assert draft.read_bytes() == FIXTURE.read_bytes()
    assert get_stage_status(tmp_path, 'chapters')['review_pending'] == [1]


def test_claude_skips_thinking_and_returns_text_blocks():
    client = object.__new__(LLMClient)
    provider = SimpleNamespace(messages=SimpleNamespace(create=Mock(return_value=SimpleNamespace(content=[
        SimpleNamespace(type='thinking', thinking='not final'),
        SimpleNamespace(type='text', text=PROSE),
    ]))))
    client._get_client_for_provider = Mock(return_value=provider)
    client._log_usage = Mock()
    assert client._generate_once(ModelRoute('claude', 'test'), 'write', 100, .7) == PROSE


def test_rejecting_real_contamination_never_publishes_manuscript(tmp_path):
    from libriscribe.utils.manuscript_integrity import save_manuscript
    path = tmp_path / 'chapter_1.md'
    path.write_text(PROSE, encoding='utf-8')
    with pytest.raises(ManuscriptIntegrityError):
        save_manuscript(path, FIXTURE.read_text(encoding='utf-8'))
    assert path.read_text(encoding='utf-8') == PROSE
