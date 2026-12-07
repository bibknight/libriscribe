import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from libriscribe.utils.file_utils import extract_json_from_markdown
from libriscribe.utils.llm_client import LLMClient
from libriscribe.utils.model_routing import ModelRoute


@pytest.mark.parametrize("raw, expected", [
    ('{"ok": true}', {"ok": True}),
    ('[{"id": 1}, {"id": 2}]', [{"id": 1}, {"id": 2}]),
    ('[{"id": 1}]', [{"id": 1}]),
    ('[]', []),
    ('```json\n[]\n```', []),
    ('Notes\n```json\n{"ok": true}\n```', {"ok": True}),
    ('{"broken":}', None),
    ('A note contained {a secret}.', None),
])
def test_json_parser(raw, expected):
    assert extract_json_from_markdown(raw) == expected


@pytest.mark.parametrize("raw", ['A note contained {a secret}.', '[{"id": 1}]', '[]'])
def test_openrouter_preserves_content_and_prompt(raw):
    class FakeOpenAI:
        pass

    client = object.__new__(LLMClient)
    provider = FakeOpenAI()
    create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]))
    provider.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
    client._get_client_for_provider = Mock(return_value=provider)
    client._log_usage = Mock()
    with patch('libriscribe.utils.llm_client._require_provider_dependency', return_value=SimpleNamespace(OpenAI=FakeOpenAI)):
        assert client._generate_once(ModelRoute('openrouter', 'auto'), 'Write a scene.', 100, 0.7) == raw
    assert create.call_args.kwargs['messages'] == [{'role': 'user', 'content': 'Write a scene.'}]
