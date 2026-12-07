"""Regression coverage for narrative extraction, version provenance and failure handling."""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from libriscribe.knowledge_base import ProjectKnowledgeBase, Chapter, Scene
from libriscribe.narrative.graph_builder import (
    NarrativeExtractionError, NarrativeGraphBuilder, chapter_source, verified_graph,
)
from libriscribe.narrative.models import NarrativeGraph
from libriscribe.narrative.invariant_checker import InvariantChecker
from libriscribe.agents.project_manager import ProjectManagerAgent
from libriscribe.utils.project_status import get_stage_status


def fact(**overrides):
    return dict(entity='Mira', entity_type='character', predicate='is_injured',
                value='left arm', evidence_quote='Mira injured her left arm.', negated=False) | overrides


@pytest.fixture
def setup(tmp_path):
    kb = ProjectKnowledgeBase(project_name='test', project_dir=tmp_path, num_chapters=2)
    llm = MagicMock()
    llm.generate_content_with_json_repair.return_value = json.dumps([fact()])
    (tmp_path / 'chapter_1.md').write_text('Mira injured her left arm.', encoding='utf-8')
    return NarrativeGraphBuilder(llm, tmp_path, kb), llm, kb


def graph(builder):
    return NarrativeGraph.load(builder.project_dir / 'narrative_graph.json')


def test_valid_empty_array_is_success(setup):
    builder, llm, _ = setup
    llm.generate_content_with_json_repair.return_value = '[]'
    assert builder.extract_from_chapter(1) == []
    assert verified_graph(graph(builder), builder.project_dir, 1)[1] == []


@pytest.mark.parametrize('response', ['{}', 'bad json', '', None, '[null]', '[42]', '[{}]'])
def test_invalid_response_is_explicit_failure(setup, response):
    builder, llm, _ = setup
    llm.generate_content_with_json_repair.return_value = response
    with pytest.raises(NarrativeExtractionError):
        builder.extract_from_chapter(1)
    assert graph(builder).extraction_failures[1]
    assert verified_graph(graph(builder), builder.project_dir, 1)[1] == [1]


@pytest.mark.parametrize('changes', [dict(entity=''), dict(entity_type='animal'), dict(negated='false'),
                                     dict(predicate='  '), dict(value=3), dict(evidence_quote='Invented.'),
                                     dict(extra='unexpected')])
def test_schema_or_evidence_failure_is_atomic(setup, changes):
    builder, llm, _ = setup
    old = builder.extract_from_chapter(1)
    llm.generate_content_with_json_repair.return_value = json.dumps([fact(value='right arm'), fact(**changes)])
    with pytest.raises(NarrativeExtractionError):
        builder.extract_from_chapter(1)
    saved = graph(builder)
    assert saved.facts == old
    assert saved.chapter_sources[1]
    assert verified_graph(saved, builder.project_dir, 1)[0].facts == []


def test_provider_exception_is_failure(setup):
    builder, llm, _ = setup
    llm.generate_content_with_json_repair.side_effect = RuntimeError('provider unavailable')
    with pytest.raises(NarrativeExtractionError):
        builder.extract_from_chapter(1)
    assert 1 in graph(builder).extraction_failures


def test_missing_chapter_is_failure(setup):
    builder, llm, _ = setup
    with pytest.raises(NarrativeExtractionError):
        builder.extract_from_chapter(2)
    llm.generate_content_with_json_repair.assert_not_called()


def test_corrupt_graph_not_overwritten(setup):
    builder, llm, _ = setup
    path = builder.project_dir / 'narrative_graph.json'
    path.write_text('corrupt', encoding='utf-8')
    with pytest.raises(NarrativeExtractionError):
        builder.extract_from_chapter(1)
    assert path.read_text() == 'corrupt'
    llm.generate_content_with_json_repair.assert_not_called()


def test_final_revision_replaces_old_facts_and_clears_failure(setup):
    builder, llm, _ = setup
    builder.extract_from_chapter(1)
    revised = builder.project_dir / 'chapter_1_revised.md'
    revised.write_text('Mira recovered.', encoding='utf-8')
    assert verified_graph(graph(builder), builder.project_dir, 1)[1] == [1]
    llm.generate_content_with_json_repair.return_value = 'invalid'
    with pytest.raises(NarrativeExtractionError):
        builder.extract_from_chapter(1)
    llm.generate_content_with_json_repair.return_value = json.dumps([fact(predicate='recovered', value='healthy', evidence_quote='Mira recovered.')])
    new = builder.extract_from_chapter(1)
    saved = graph(builder)
    assert saved.facts == new
    assert saved.extraction_failures == {}
    assert saved.chapter_sources[1].startswith('chapter_1_revised.md:')
    assert verified_graph(saved, builder.project_dir, 1)[1] == []


def test_revision_empty_facts_removes_obsolete_facts(setup):
    builder, llm, _ = setup
    builder.extract_from_chapter(1)
    llm.generate_content_with_json_repair.return_value = '[]'
    builder.extract_from_chapter(1)
    assert graph(builder).facts == []


def test_same_chapter_dedup_but_cross_chapter_provenance_retained(setup):
    builder, llm, _ = setup
    llm.generate_content_with_json_repair.return_value = json.dumps([fact(), fact(entity='mira')])
    assert len(builder.extract_from_chapter(1)) == 1
    (builder.project_dir / 'chapter_2.md').write_text('Mira injured her left arm.', encoding='utf-8')
    builder.extract_from_chapter(2)
    assert [f.chapter for f in graph(builder).facts] == [1, 2]
    llm.generate_content_with_json_repair.return_value = '[]'
    builder.extract_from_chapter(1)
    assert [f.chapter for f in graph(builder).facts] == [2]


def test_original_change_invalidates_revised_source(setup):
    builder, _, _ = setup
    original = builder.project_dir / 'chapter_1.md'
    (builder.project_dir / 'chapter_1_revised.md').write_text(original.read_text(), encoding='utf-8')
    builder.extract_from_chapter(1)
    original.write_text('A new draft.', encoding='utf-8')
    assert verified_graph(graph(builder), builder.project_dir, 1)[1] == [1]


def test_legacy_graph_is_unverified(setup):
    builder, _, _ = setup
    builder.extract_from_chapter(1)
    old = graph(builder)
    old.chapter_sources = {}
    assert verified_graph(old, builder.project_dir, 1)[0].facts == []


def test_fact_evidence_whitespace_normalized(setup):
    builder, _, _ = setup
    (builder.project_dir / 'chapter_1.md').write_text('Mira injured\nher left arm.', encoding='utf-8')
    assert len(builder.extract_from_chapter(1)) == 1


def test_cancel_then_reestablish_state_and_no_future_leak(setup):
    builder, llm, _ = setup
    injury = builder.extract_from_chapter(1)[0]
    g = graph(builder)
    g.add_fact(injury.model_copy(update={'chapter': 2, 'negated': True}))
    g.add_fact(injury.model_copy(update={'chapter': 3}))
    assert len(g.get_active_facts(before_chapter=2)) == 1
    assert g.get_active_facts(before_chapter=3) == []
    assert len(g.get_active_facts()) == 1


def test_cancellation_does_not_remove_other_values(setup):
    builder, _, _ = setup
    injury = builder.extract_from_chapter(1)[0]
    g = graph(builder)
    g.add_fact(injury.model_copy(update={'value': 'right arm'}))
    g.add_fact(injury.model_copy(update={'chapter': 2, 'negated': True}))
    assert [f.value for f in g.get_active_facts()] == ['right arm']


def test_atomic_save_failure_preserves_existing_file(setup):
    builder, _, _ = setup
    builder.extract_from_chapter(1)
    path = builder.project_dir / 'narrative_graph.json'
    before = path.read_bytes()
    with patch('libriscribe.narrative.models.os.replace', side_effect=OSError('disk failure')):
        with pytest.raises(NarrativeExtractionError):
            builder.extract_from_chapter(1)
    assert path.read_bytes() == before


def test_manager_failure_propagates_to_pending_review(setup):
    builder, llm, kb = setup
    manager = ProjectManagerAgent(llm)
    manager.project_dir = builder.project_dir
    manager.project_knowledge_base = kb
    llm.generate_content_with_json_repair.return_value = 'broken'
    with patch.object(manager, 'write_chapter'), patch.object(manager, 'review_content'), patch.object(manager, 'edit_chapter'), patch.object(manager, 'edit_style'), patch.object(manager, 'run_pacing_analysis', return_value=None):
        kb.review_preference = 'AI'
        with pytest.raises(NarrativeExtractionError):
            manager.write_and_review_chapter(1)
    status = get_stage_status(builder.project_dir, 'chapters')
    assert status['status'] == 'failed'
    assert status['review_pending'] == [1]


def test_manager_does_not_report_clean_if_unverified(setup, capsys):
    builder, llm, kb = setup
    kb.chapters[1] = Chapter(chapter_number=1, title='Test', scenes=[Scene(scene_number=1)])
    manager = ProjectManagerAgent(llm)
    manager.project_dir = builder.project_dir
    manager.project_knowledge_base = kb
    manager.check_narrative_violations(1)
    assert 'Continuity unverified' in capsys.readouterr().out


def test_source_changes_during_model_call(setup):
    builder, llm, _ = setup
    def mutate(*args, **kwargs):
        (builder.project_dir / 'chapter_1.md').write_text('Different text.', encoding='utf-8')
        return json.dumps([fact()])
    llm.generate_content_with_json_repair.side_effect = mutate
    with pytest.raises(NarrativeExtractionError):
        builder.extract_from_chapter(1)
    assert graph(builder).facts == []


def test_same_chapter_reestablished_state_is_not_deduplicated(setup):
    builder, llm, _ = setup
    (builder.project_dir / 'chapter_1.md').write_text('Mira injured her left arm. She recovered. Mira injured her left arm again.', encoding='utf-8')
    llm.generate_content_with_json_repair.return_value = json.dumps([
        fact(), fact(negated=True, evidence_quote='She recovered.'),
        fact(evidence_quote='Mira injured her left arm again.'),
    ])
    assert len(builder.extract_from_chapter(1)) == 3
    assert len(graph(builder).get_active_facts()) == 1
    assert len({f.fact_id for f in graph(builder).facts}) == 3


def test_overlong_evidence_rejected(setup):
    builder, llm, _ = setup
    quote = 'Mira ' * 61
    (builder.project_dir / 'chapter_1.md').write_text(quote, encoding='utf-8')
    llm.generate_content_with_json_repair.return_value = json.dumps([fact(evidence_quote=quote)])
    with pytest.raises(NarrativeExtractionError):
        builder.extract_from_chapter(1)


def test_final_revision_used_after_editor_and_style(setup):
    builder, llm, kb = setup
    manager = ProjectManagerAgent(llm)
    manager.project_dir = builder.project_dir
    manager.project_knowledge_base = kb
    kb.review_preference = 'AI'
    revised = builder.project_dir / 'chapter_1_revised.md'
    llm.generate_content_with_json_repair.return_value = json.dumps([fact(evidence_quote='Mira injured her left arm.')])
    with patch.object(manager, 'review_content'), patch.object(manager, 'run_pacing_analysis', return_value=None), patch.object(manager, 'edit_chapter', side_effect=lambda *a, **kw: revised.write_text('Draft edit.')), patch.object(manager, 'edit_style', side_effect=lambda *a: revised.write_text('Mira injured her left arm. Polished.')):
        manager._review_written_chapter(1)
    assert 'Polished.' in llm.generate_content_with_json_repair.call_args.args[0]
    assert llm.generate_content_with_json_repair.call_count == 1
    assert graph(builder).chapter_sources[1].startswith('chapter_1_revised.md:')
