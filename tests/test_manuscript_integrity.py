from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from libriscribe.agents.chapter_writer import ChapterWriterAgent
from libriscribe.agents.editor import EditorAgent
from libriscribe.agents.project_manager import ProjectManagerAgent
from libriscribe.agents.style_editor import StyleEditorAgent
from libriscribe.knowledge_base import ProjectKnowledgeBase
from libriscribe.utils.manuscript_integrity import (
    ManuscriptIntegrityError, generate_manuscript, save_manuscript, validate_manuscript,
)

PROSE = '**Scene 1: Arrival**\n\nMercer stood in the rain. "The constraints are clear," he said.'
BAD = "Here's a thinking process:\nFirst, I need to rewrite the scene."


@pytest.mark.parametrize('candidate', [
    '', '   ', BAD, '<think>Planning.</think>\n' + PROSE,
    '### Review and Revision of Chapter 1: Arrival\nThe provided chapter needs work.',
    '- **Input:** A chapter excerpt\n- **Output Format:** JSON',
    'WORLD CONTEXT (maintain consistency):\n' + PROSE + '\nPlease format any JSON output in markdown code blocks',
    'Begin the scene with the title: **Scene 1: Arrival**',
    '[Scene 1 content unavailable]', '{"scene": "Arrival"}',
    '**Scene 1: Arrival**', '## Chapter 1: Arrival',
    'Here is my review.\n```markdown\n' + PROSE + '\n```',
    PROSE + '\n```json\n{}\n```',
])
def test_rejects_contaminated_or_empty_candidates(candidate):
    with pytest.raises(ManuscriptIntegrityError):
        validate_manuscript(candidate)


def test_preserves_clean_prose_and_dialogue():
    assert validate_manuscript(PROSE) == PROSE


def test_accepts_single_markdown_wrapper_with_windows_line_endings():
    assert validate_manuscript(('```markdown\n' + PROSE + '\n```').replace('\n', '\r\n')) == PROSE


@pytest.mark.parametrize('candidate', [
    PROSE,
    PROSE + '\n\n**Scene 1: Arrival again**\nHe walked.',
    '**Scene 2: Leaving**\nHe walked.\n\n' + PROSE,
    PROSE + '\n\n**Scene 2: Leaving**',
])
def test_missing_duplicate_reordered_or_empty_scenes_rejected(candidate):
    with pytest.raises(ManuscriptIntegrityError):
        validate_manuscript(candidate, expected_scenes=[1, 2])


def test_wrong_scene_rejected():
    with pytest.raises(ManuscriptIntegrityError):
        validate_manuscript(PROSE, scene_number=2)


def test_retry_recovers_and_does_not_echo_bad_response():
    generate = MagicMock(side_effect=[BAD, PROSE])
    assert generate_manuscript(generate, 'write scene', scene_number=1) == PROSE
    assert generate.call_count == 2
    assert 'Previous response rejected' in generate.call_args.args[0]
    assert BAD not in generate.call_args.args[0]


def test_retry_exhaustion_is_explicit():
    generate = MagicMock(return_value=BAD)
    with pytest.raises(ManuscriptIntegrityError):
        generate_manuscript(generate, 'write scene')
    assert generate.call_count == 2


def test_save_preserves_prior_file_on_rejection(tmp_path):
    path = tmp_path / 'chapter.md'
    path.write_text(PROSE, encoding='utf-8')
    with pytest.raises(ManuscriptIntegrityError):
        save_manuscript(path, BAD)
    assert path.read_text(encoding='utf-8') == PROSE


def test_atomic_write_error_preserves_prior_file(tmp_path):
    path = tmp_path / 'chapter.md'
    path.write_text(PROSE, encoding='utf-8')
    with patch('libriscribe.utils.manuscript_integrity.os.replace', side_effect=OSError('disk error')):
        with pytest.raises(OSError):
            save_manuscript(path, PROSE + '\nHe left.')
    assert path.read_text(encoding='utf-8') == PROSE
    assert list(tmp_path.iterdir()) == [path]


def test_writer_rejects_bad_scene_without_publishing_chapter(tmp_path):
    kb = ProjectKnowledgeBase(project_name='Test', title='Test')
    kb.project_dir = tmp_path
    llm = MagicMock()
    llm.generate_content.return_value = BAD
    with pytest.raises(ManuscriptIntegrityError):
        ChapterWriterAgent(llm).execute(kb, 1)
    assert not (tmp_path / 'chapter_1.md').exists()
    assert llm.generate_content.call_count == 2


def test_editor_rejects_bad_output_and_preserves_previous_revision(tmp_path):
    kb = ProjectKnowledgeBase(project_name='Test', title='Test')
    kb.project_dir = tmp_path
    (tmp_path / 'chapter_1.md').write_text(PROSE, encoding='utf-8')
    revised = tmp_path / 'chapter_1_revised.md'
    revised.write_text(PROSE, encoding='utf-8')
    llm = MagicMock()
    llm.generate_content.return_value = BAD
    with patch('libriscribe.agents.editor.ContentReviewerAgent') as reviewer:
        reviewer.return_value.execute.return_value = {'review': 'Improve pacing.'}
        with pytest.raises(ManuscriptIntegrityError):
            EditorAgent(llm).execute(kb, 1)
    assert revised.read_text(encoding='utf-8') == PROSE


def test_style_editor_polishes_revision_not_original(tmp_path):
    kb = ProjectKnowledgeBase(project_name='Test', title='Test')
    kb.project_dir = tmp_path
    original = tmp_path / 'chapter_1.md'
    original.write_text(PROSE, encoding='utf-8')
    revised = tmp_path / 'chapter_1_revised.md'
    revised.write_text(PROSE + '\nHe opened the door.', encoding='utf-8')
    llm = MagicMock()
    llm.generate_content.return_value = PROSE + '\nHe closed the door.'
    StyleEditorAgent(llm).execute(kb, 1)
    assert original.read_text(encoding='utf-8') == PROSE
    assert 'He opened the door.' in llm.generate_content.call_args.args[0]
    assert 'He closed the door.' in revised.read_text(encoding='utf-8')


def test_manager_propagates_manuscript_agent_failure():
    manager = ProjectManagerAgent()
    manager.project_knowledge_base = ProjectKnowledgeBase(project_name='Test', title='Test')
    agent = MagicMock()
    agent.execute.side_effect = ManuscriptIntegrityError('bad prose')
    manager.agents['chapter_writer'] = agent
    with patch.object(manager, '_mark_stage_failed') as failed:
        with pytest.raises(ManuscriptIntegrityError):
            manager.run_agent('chapter_writer', chapter_number=1)
        failed.assert_called_once_with('chapters', 'bad prose')


def test_exact_prompt_echo_rejected_even_without_known_markers():
    generate = MagicMock(return_value='Compose a paragraph about a person.')
    with pytest.raises(ManuscriptIntegrityError, match='prompt echoed'):
        generate_manuscript(generate, 'Compose a paragraph about a person.')


def test_style_editor_rejects_bad_candidate_and_preserves_revision(tmp_path):
    kb = ProjectKnowledgeBase(project_name='Test', title='Test')
    kb.project_dir = tmp_path
    original = tmp_path / 'chapter_1.md'
    original.write_text(PROSE, encoding='utf-8')
    revised = tmp_path / 'chapter_1_revised.md'
    revised.write_text(PROSE + '\nHe opened the door.', encoding='utf-8')
    llm = MagicMock()
    llm.generate_content.return_value = BAD
    with pytest.raises(ManuscriptIntegrityError):
        StyleEditorAgent(llm).execute(kb, 1)
    assert original.read_text(encoding='utf-8') == PROSE
    assert revised.read_text(encoding='utf-8') == PROSE + '\nHe opened the door.'


def test_optional_scene_rewrite_preserves_valid_original_after_rejection():
    from libriscribe.agents.content_quality import QualityAxis, QualityReport
    llm = MagicMock()
    llm.generate_content.return_value = BAD
    report = QualityReport(chapter_number=1, axes=[QualityAxis(name='cliche_density', score=0.3, flagged_excerpts=[], recommendation='Improve imagery.')], overall_score=0.3, priority_fix='Improve imagery.')
    with patch('libriscribe.agents.content_quality.ContentQualityAgent') as quality:
        quality.return_value.score_prose.return_value = report
        assert ChapterWriterAgent(llm)._maybe_rewrite_scene(PROSE, 1, 1) == PROSE
    assert llm.generate_content.call_count == 2
