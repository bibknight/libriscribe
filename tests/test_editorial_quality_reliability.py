"""Patch 06: valid assessments, post-rewrite comparison, and source provenance."""
import json
from unittest.mock import MagicMock

import pytest

from libriscribe.agents.chapter_writer import ChapterWriterAgent
from libriscribe.agents.content_quality import ContentQualityAgent, QUALITY_AXES
from libriscribe.agents.pacing_agent import PacingAgent, PACING_AXES
from libriscribe.agents.project_manager import ProjectManagerAgent
from libriscribe.knowledge_base import ProjectKnowledgeBase
from libriscribe.narrative.graph_builder import chapter_source
from libriscribe.utils.assessment import prose_hash

PROSE = '**Scene 1: Arrival**\n\nMercer stood in the rain.'
REWRITE = '**Scene 1: Arrival**\n\nMercer waited beneath the awning as the rain fell.'


def payload(score=0.4, pacing=False):
    names = PACING_AXES if pacing else QUALITY_AXES
    key = 'chapter_assessments' if pacing else 'flagged_excerpts'
    return {'axes': [dict(name=name, score=score, recommendation='Improve precision.', **{key: []}) for name in names]}


def response(score=0.4, pacing=False):
    return json.dumps(payload(score, pacing))


@pytest.fixture
def setup(tmp_path):
    kb = ProjectKnowledgeBase(project_name='test', project_dir=tmp_path, num_chapters=2)
    llm = MagicMock()
    llm.generate_content_with_json_repair.return_value = response()
    (tmp_path / 'chapter_1.md').write_text(PROSE, encoding='utf-8')
    return kb, llm, tmp_path


@pytest.mark.parametrize('score', [-.1, 1.1, float('nan'), float('inf'), True, '0.4', None])
def test_invalid_quality_scores(score, setup):
    _, llm, _ = setup
    llm.generate_content_with_json_repair.return_value = response(score)
    assert ContentQualityAgent(llm).score_prose(PROSE) is None


@pytest.mark.parametrize('kind', ['missing', 'duplicate', 'unknown', 'extra_field', 'missing_field', 'bad_notes', 'invented_quote', 'blank_recommendation'])
def test_invalid_quality_axes(kind, setup):
    _, llm, _ = setup
    data = payload()
    axes = data['axes']
    if kind == 'missing': axes.pop()
    elif kind == 'duplicate': axes[1]['name'] = axes[0]['name']
    elif kind == 'unknown': axes[0]['name'] = 'unknown'
    elif kind == 'extra_field': axes[0]['extra'] = True
    elif kind == 'missing_field': axes[0].pop('score')
    elif kind == 'bad_notes': axes[0]['flagged_excerpts'] = 'Mercer'
    elif kind == 'invented_quote': axes[0]['flagged_excerpts'] = ['Invented quote']
    elif kind == 'blank_recommendation': axes[0]['recommendation'] = ' '
    llm.generate_content_with_json_repair.return_value = json.dumps(data)
    assert ContentQualityAgent(llm).score_prose(PROSE) is None


def test_real_zero_is_valid(setup):
    _, llm, _ = setup
    llm.generate_content_with_json_repair.return_value = response(0)
    report = ContentQualityAgent(llm).score_prose(PROSE)
    assert report.status == 'succeeded' and report.overall_score == 0


def test_quality_includes_zero_dialogue_axis(setup):
    _, llm, _ = setup
    data = payload(1)
    data['axes'][2]['score'] = 0
    llm.generate_content_with_json_repair.return_value = json.dumps(data)
    assert ContentQualityAgent(llm).score_prose(PROSE).overall_score == .8


def test_exact_quote_accepted(setup):
    _, llm, _ = setup
    data = payload()
    data['axes'][0]['flagged_excerpts'] = ['Mercer stood in the rain.']
    llm.generate_content_with_json_repair.return_value = json.dumps(data)
    assert ContentQualityAgent(llm).score_prose(PROSE) is not None


@pytest.mark.parametrize('candidate_score, accepted', [(0.8, True), (0.3, False), (0.4, False), (None, False)])
def test_rewrite_assessed_before_acceptance(candidate_score, accepted, setup):
    _, llm, _ = setup
    llm.generate_content.return_value = REWRITE
    llm.generate_content_with_json_repair.side_effect = [response(), response(candidate_score)] + ([response(None)] if candidate_score is None else [])
    result = ChapterWriterAgent(llm)._maybe_rewrite_scene(PROSE, 1, 1)
    assert result == (REWRITE if accepted else PROSE)
    assert llm.generate_content_with_json_repair.call_count == (3 if candidate_score is None else 2)
    assert REWRITE in llm.generate_content_with_json_repair.call_args.args[0]


def test_failed_initial_assessment_does_not_trigger_rewrite(setup):
    _, llm, _ = setup
    llm.generate_content_with_json_repair.return_value = '{}'
    assert ChapterWriterAgent(llm)._maybe_rewrite_scene(PROSE, 1, 1) == PROSE
    llm.generate_content.assert_not_called()


def test_preferred_version_and_fingerprint(setup):
    kb, llm, path = setup
    (path / 'chapter_1_revised.md').write_text(REWRITE, encoding='utf-8')
    agent = ContentQualityAgent(llm)
    original = agent.execute(kb, 1, original=True)
    preferred = agent.execute(kb, 1)
    assert original.content_sha256 == prose_hash(PROSE)
    assert preferred.content_sha256 == prose_hash(REWRITE)
    assert preferred.source == chapter_source(path, 1)[1]
    assert REWRITE in llm.generate_content_with_json_repair.call_args.args[0]
    assert (path / 'quality_chapter_1_original.json').is_file()


def test_failure_replaces_stale_report_without_score(setup):
    kb, llm, path = setup
    agent = ContentQualityAgent(llm)
    assert agent.execute(kb, 1) is not None
    llm.generate_content_with_json_repair.return_value = 'bad'
    assert agent.execute(kb, 1) is None
    data = json.loads((path / 'quality_chapter_1.json').read_text())
    assert data['status'] == 'failed' and 'overall_score' not in data


def test_stale_quality_not_injected(setup):
    kb, llm, path = setup
    ContentQualityAgent(llm).execute(kb, 1)
    writer = ChapterWriterAgent(llm)
    assert 'Improve precision' in writer._build_style_hints(2, path)
    (path / 'chapter_1_revised.md').write_text(REWRITE, encoding='utf-8')
    assert writer._build_style_hints(2, path) == ''


def test_quality_fails_when_source_changes_during_assessment(setup):
    kb, llm, path = setup
    def mutate(*args, **kwargs):
        (path / 'chapter_1.md').write_text(REWRITE, encoding='utf-8')
        return response()
    llm.generate_content_with_json_repair.side_effect = mutate
    assert ContentQualityAgent(llm).execute(kb, 1) is None


@pytest.mark.parametrize('bad', ['{}', '{"axes": []}', '[]', response(2, pacing=True), response('0.4', pacing=True)])
def test_pacing_failure_is_explicit(setup, bad):
    kb, llm, path = setup
    llm.generate_content_with_json_repair.return_value = bad
    assert PacingAgent(llm).execute(kb, [1]) is None
    report = json.loads((path / 'pacing_report.json').read_text())
    assert report['status'] == 'failed' and 'overall_score' not in report


def test_pacing_refuses_partial_chapter_set(setup):
    kb, llm, _ = setup
    assert PacingAgent(llm).execute(kb, [1, 2]) is None
    llm.generate_content_with_json_repair.assert_not_called()


def test_pacing_provenance(setup):
    kb, llm, path = setup
    llm.generate_content_with_json_repair.return_value = response(pacing=True)
    report = PacingAgent(llm).execute(kb, [1])
    assert report.chapter_sources == {1: chapter_source(path, 1)[1]}


@pytest.mark.parametrize('score, rejected', [(0.2, True), (0.8, False), (None, False)])
def test_chapter_quality_selection(setup, score, rejected):
    kb, llm, path = setup
    manager = ProjectManagerAgent(llm)
    manager.project_dir = path
    manager.project_knowledge_base = kb
    manager.agents["content_quality"] = ContentQualityAgent(llm)
    baseline = ContentQualityAgent(llm).execute(kb, 1, original=True)
    revised = path / 'chapter_1_revised.md'
    revised.write_text(REWRITE, encoding='utf-8')
    llm.generate_content_with_json_repair.return_value = response(score)
    manager._verify_final_quality(1, baseline)
    assert revised.exists() is not rejected
    assert (path / 'chapter_1.md').read_text() == PROSE
    if rejected:
        archived = list(path.glob('chapter_1_rejected_quality_*.md'))
        assert len(archived) == 1 and archived[0].read_text() == REWRITE
        report = json.loads((path / 'quality_chapter_1.json').read_text())
        assert report['source'] == chapter_source(path, 1)[1]
        assert report['overall_score'] == baseline.overall_score
