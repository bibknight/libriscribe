"""Regression tests for failure propagation; all model calls are mocked."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import typer

from libriscribe import main
from libriscribe.agents.project_manager import ProjectManagerAgent
from libriscribe.configuration import ErrorMode, OutputFormat, StageMode
from libriscribe.knowledge_base import ProjectKnowledgeBase
from libriscribe.utils.manuscript_integrity import ManuscriptIntegrityError
from libriscribe.utils.project_status import get_stage_status, update_stage_status
from libriscribe.workflow_state import inspect_project_progress


@pytest.fixture
def manager(tmp_path):
    mgr = ProjectManagerAgent()
    mgr.project_dir = tmp_path
    mgr.project_knowledge_base = ProjectKnowledgeBase(
        project_name="test", title="Test Novel", language="English",
        logline="A complete logline", outline="# Outline", num_chapters=2,
        num_characters=0, worldbuilding_needed=False,
    )
    mgr.project_knowledge_base.project_dir = tmp_path
    mgr.save_project_data()
    return mgr


def draft(manager, number, revised=False, body=None):
    path = manager.project_dir / f"chapter_{number}{'_revised' if revised else ''}.md"
    path.write_text(body if body is not None else f"# Chapter {number}\n\n{'Revised' if revised else 'Original'} prose {number}.", encoding="utf-8")
    return path


def status(manager, stage):
    return get_stage_status(manager.project_dir, stage)


def test_partial_book_is_not_a_failed_chapter(manager):
    manager.agents['chapter_writer'] = MagicMock()
    manager.agents['chapter_writer'].execute.side_effect = lambda **kwargs: draft(manager, kwargs['chapter_number'])
    manager.write_chapter(1)
    assert status(manager, 'chapters')['status'] == 'in_progress'
    assert status(manager, 'chapters')['missing_chapters'] == [2]
    manager.write_chapter(2)
    assert status(manager, 'chapters')['status'] == 'complete'


def test_writer_returning_without_artifact_is_failure(manager):
    manager.agents['chapter_writer'] = MagicMock()
    with pytest.raises(RuntimeError, match='not saved'):
        manager.write_chapter(1)
    assert status(manager, 'chapters')['status'] == 'failed'


def test_review_failure_persists_and_resume_reuses_original(manager):
    with patch.object(manager, 'write_chapter', side_effect=lambda n: draft(manager, n)) as write:
        with patch.object(manager, '_review_written_chapter', side_effect=RuntimeError('review failed')):
            with pytest.raises(RuntimeError, match='review failed'):
                manager.write_and_review_chapter(1)
        original = (manager.project_dir / 'chapter_1.md').read_bytes()
        assert status(manager, 'chapters')['review_pending'] == [1]
        assert status(manager, 'chapters')['status'] == 'failed'
        manager.save_project_data()
        assert status(manager, 'chapters')['status'] == 'failed'
        progress = inspect_project_progress(manager.project_dir, manager.project_knowledge_base)
        assert progress.missing_chapters == [1, 2]
        assert progress.chapter_numbers_complete == []
        with patch.object(manager, '_review_written_chapter') as review:
            manager.write_and_review_chapter(1)
            review.assert_called_once_with(1)
        assert write.call_count == 1
        assert (manager.project_dir / 'chapter_1.md').read_bytes() == original
        assert status(manager, 'chapters')['review_pending'] == []
        assert status(manager, 'chapters')['status'] == 'in_progress'
        with patch.object(manager, '_review_written_chapter'):
            manager.write_and_review_chapter(2)
        assert status(manager, 'chapters')['status'] == 'complete'
        assert status(manager, 'chapters')['completed_chapters'] == [1, 2]


def test_continue_after_failure_does_not_clear_other_review_checkpoint(manager):
    with patch.object(manager, 'write_chapter', side_effect=lambda n: draft(manager, n)):
        with patch.object(manager, '_review_written_chapter', side_effect=[RuntimeError('review failed'), None]):
            with pytest.raises(RuntimeError):
                manager.write_and_review_chapter(1)
            manager.write_and_review_chapter(2)
    assert status(manager, 'chapters')['review_pending'] == [1]
    assert status(manager, 'chapters')['status'] == 'failed'


def test_interrupted_review_of_contaminated_draft_does_not_overwrite(manager):
    path = draft(manager, 1, body='Thinking Process:\nAnalyze the request.')
    update_stage_status(manager.project_dir, 'chapters', 'in_progress', review_pending=[1])
    with patch.object(manager, 'write_chapter') as write:
        with pytest.raises(ManuscriptIntegrityError):
            manager.write_and_review_chapter(1)
        write.assert_not_called()
    assert path.read_text(encoding='utf-8').startswith('Thinking Process:')


@pytest.mark.parametrize('result', [{}, {'review': ''}, None])
def test_missing_content_review_is_failure(manager, result):
    manager.agents['content_reviewer'] = MagicMock()
    manager.agents['content_reviewer'].execute.return_value = result
    with pytest.raises(RuntimeError, match='Content review failed'):
        manager.review_content(1)


def test_checkpoint_error_is_propagated(manager):
    with patch.object(manager.project_knowledge_base.__class__, 'save_to_file', side_effect=OSError('disk error')):
        with pytest.raises(OSError, match='disk error'):
            manager.checkpoint()


def test_concept_failure_does_not_use_prior_concept_as_success(manager):
    manager.agents['concept_generator'] = MagicMock()
    manager.agents['concept_generator'].execute.return_value = None
    with pytest.raises(RuntimeError, match='no concept'):
        manager.generate_concept()
    assert status(manager, 'concept')['status'] == 'failed'
    manager.save_project_data()
    assert inspect_project_progress(manager.project_dir, manager.project_knowledge_base).next_step == 'concept'


def test_export_missing_chapter_preserves_existing_export(manager):
    draft(manager, 1)
    target = manager.project_dir / 'manuscript_original.md'
    target.write_text('Previous export', encoding='utf-8')
    with pytest.raises(FileNotFoundError):
        manager.format_book(str(manager.project_dir / 'manuscript.md'))
    assert target.read_text(encoding='utf-8') == 'Previous export'
    assert status(manager, 'formatting')['status'] == 'failed'
    manager.save_project_data()
    assert status(manager, 'formatting')['status'] == 'failed'


def test_export_blocks_incomplete_review_even_when_all_files_exist(manager):
    draft(manager, 1)
    draft(manager, 2)
    update_stage_status(manager.project_dir, 'chapters', 'failed', review_pending=[2])
    with pytest.raises(RuntimeError, match='export blocked'):
        manager.format_book(str(manager.project_dir / 'manuscript.md'))
    assert not (manager.project_dir / 'manuscript_original.md').exists()


def test_export_rejects_known_contamination(manager):
    draft(manager, 1)
    draft(manager, 2, body='Thinking Process:\nAnalyze the request.')
    with pytest.raises(ManuscriptIntegrityError):
        manager.format_book(str(manager.project_dir / 'manuscript.md'))
    assert status(manager, 'formatting')['status'] == 'failed'


def test_original_only_export_returns_actual_artifact(manager):
    draft(manager, 1)
    draft(manager, 2)
    paths = manager.format_book(str(manager.project_dir / 'manuscript.md'))
    assert [p.name for p in paths] == ['manuscript_original.md']
    assert paths[0].exists()
    assert status(manager, 'formatting')['artifacts'] == ['manuscript_original.md']
    assert inspect_project_progress(manager.project_dir, manager.project_knowledge_base).next_step == 'complete'
    paths[0].unlink()
    assert inspect_project_progress(manager.project_dir, manager.project_knowledge_base).next_step == 'formatting'


def test_markdown_export_uses_actual_revised_text_and_falls_back(manager):
    draft(manager, 1)
    draft(manager, 2)
    draft(manager, 1, revised=True)
    paths = manager.format_book(str(manager.project_dir / 'manuscript.md'))
    original, revised = [p.read_text(encoding='utf-8') for p in paths]
    assert 'Original prose 1.' in original and 'Revised prose 1.' not in original
    assert 'Revised prose 1.' in revised and 'Original prose 1.' not in revised
    assert 'Original prose 2.' in revised
    paths[1].unlink()
    assert not inspect_project_progress(manager.project_dir, manager.project_knowledge_base).manuscript_exists


def test_failed_revised_pdf_does_not_replace_previous_outputs(manager):
    draft(manager, 1)
    draft(manager, 2)
    draft(manager, 1, revised=True)
    target = manager.project_dir / 'manuscript.pdf'
    original = manager.project_dir / 'manuscript_original.pdf'
    target.write_bytes(b'old revised')
    original.write_bytes(b'old original')
    manager.llm_client = MagicMock()
    manager.llm_client.generate_content.side_effect = ['Valid prose.', '']
    with patch.object(manager, 'markdown_to_pdf', side_effect=lambda text, path: Path(path).write_bytes(b'%PDF-1.4\n%%EOF\n')):
        with pytest.raises(RuntimeError, match='empty content'):
            manager.format_book(str(target))
    assert original.read_bytes() == b'old original'
    assert target.read_bytes() == b'old revised'
    assert status(manager, 'formatting')['status'] == 'failed'
    assert not inspect_project_progress(manager.project_dir, manager.project_knowledge_base).manuscript_exists


def test_pdf_header_failure_blocks_export(manager):
    draft(manager, 1)
    draft(manager, 2)
    manager.llm_client = MagicMock()
    manager.llm_client.generate_content.return_value = 'Valid prose.'
    with patch.object(manager, 'markdown_to_pdf', side_effect=lambda text, path: Path(path).write_bytes(b'not PDF')):
        with pytest.raises(RuntimeError, match='Invalid PDF header'):
            manager.format_book(str(manager.project_dir / 'manuscript.pdf'))
    assert not (manager.project_dir / 'manuscript_original.pdf').exists()


def test_real_pdf_renderer_with_mocked_ascii_model_response(manager):
    draft(manager, 1)
    draft(manager, 2)
    manager.llm_client = MagicMock()
    manager.llm_client.generate_content.return_value = '# Chapter 1\n\nValid prose.\n\n# Chapter 2\n\nMore prose.'
    result = manager.format_book(str(manager.project_dir / 'manuscript.pdf'))
    content = result[0].read_bytes()
    assert content.startswith(b'%PDF-') and b'%%EOF' in content[-1024:]


@pytest.mark.parametrize('error_mode,expected_calls', [(ErrorMode.STOP, 1), (ErrorMode.CONTINUE, 2)])
def test_cli_chapter_failure_reports_incomplete_not_success(manager, capsys, error_mode, expected_calls):
    with patch.object(main, 'project_manager', manager), patch.object(main, 'confirm_full_book_run', return_value=True):
        with patch.object(manager, 'write_and_review_chapter', side_effect=RuntimeError('failure')) as write:
            with pytest.raises(typer.Exit) as exc:
                main.write_and_review_chapters(manager.project_knowledge_base, StageMode.AUTO, error_mode)
        assert write.call_count == expected_calls
        assert exc.value.exit_code == 1
    output = capsys.readouterr().out
    assert 'Export blocked' in output
    assert 'Chapter writing process completed!' not in output


def test_cli_resumes_review_pending_draft(manager):
    draft(manager, 1)
    draft(manager, 2)
    update_stage_status(manager.project_dir, 'chapters', 'failed', review_pending=[1])
    with patch.object(main, 'project_manager', manager), patch.object(main, 'confirm_full_book_run', return_value=True):
        with patch.object(manager, 'write_and_review_chapter') as run:
            assert main.write_and_review_chapters(manager.project_knowledge_base, StageMode.AUTO)
            run.assert_called_once_with(1)


def test_cli_declined_chapter_run_does_not_claim_success(manager, capsys):
    with patch.object(main, 'project_manager', manager), patch.object(main, 'confirm_full_book_run', return_value=False):
        assert main.write_and_review_chapters(manager.project_knowledge_base, StageMode.AUTO) is False
    assert 'Chapter writing process completed!' not in capsys.readouterr().out


def test_cli_export_failure_does_not_print_success(manager, capsys):
    with patch.object(main, 'project_manager', manager), patch.object(manager, 'format_book', side_effect=RuntimeError('export failed')):
        with pytest.raises(typer.Exit) as exc:
            main.format_book(manager.project_knowledge_base, StageMode.AUTO, OutputFormat.MARKDOWN)
    assert exc.value.exit_code == 1
    assert 'Book formatted and saved' not in capsys.readouterr().out
