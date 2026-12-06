import ast
import asyncio
import base64
import io
import json
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner

from voicegenhub.cli import cli
from voicegenhub.providers.base import AudioFormat, TTSRequest, TTSError
from voicegenhub.providers.factory import ProviderFactory
from voicegenhub.providers.qwen import QwenTTSProvider, _embed_request_payload


def _wav_bytes(duration: float = 0.1, sample_rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(b"\0\0" * int(sample_rate * duration))
    return buffer.getvalue()


def _make_provider(**config):
    provider = QwenTTSProvider(config={"backend": "kaggle", **config})
    provider._initialized = True
    return provider


def _stub_connector(monkeypatch, run_python):
    import kaggle_connector

    monkeypatch.setattr(
        kaggle_connector, "get_kaggle_username", lambda: "user", raising=False
    )
    monkeypatch.setattr(
        kaggle_connector.JobManager, "run_python", run_python, raising=False
    )


def test_kaggle_backend_returns_remote_audio_without_local_model(monkeypatch):
    calls = {}

    def fake_run_python(_manager, source, **kwargs):
        calls["source"] = source
        calls["kwargs"] = kwargs
        return _wav_bytes()

    _stub_connector(monkeypatch, fake_run_python)
    response = asyncio.run(
        _make_provider().synthesize(
            TTSRequest(text="hello", voice_id="Ryan", language="en")
        )
    )

    assert response.audio_data.startswith(b"RIFF")
    assert response.sample_rate == 24000
    assert response.duration == pytest.approx(0.1)
    assert response.metadata["execution"] == "kaggle"
    assert calls["kwargs"]["kernel_ids"] == ["user/voicegenhub-qwen"]
    assert calls["kwargs"]["output_file"] == "voicegenhub_output.wav"
    assert '"text": "hello"' in calls["source"]
    assert '"language": "english"' in calls["source"]


def test_kaggle_backend_forwards_seed_model_accelerator_and_instruct(monkeypatch):
    calls = {}

    def fake_run_python(_manager, source, **kwargs):
        calls["source"] = source
        calls["kwargs"] = kwargs
        return _wav_bytes()

    _stub_connector(monkeypatch, fake_run_python)
    response = asyncio.run(
        _make_provider().synthesize(
            TTSRequest(
                text="hello",
                voice_id="Ryan",
                language="en",
                extra_params={
                    "seed": 7,
                    "temperature": 0.3,
                    "instruct": "speak softly",
                    "model_name_or_path": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                    "accelerator": "nvidia-p100",
                },
            )
        )
    )

    assert response.metadata["accelerator"] == "nvidia-p100"
    assert response.metadata["model"] == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    assert calls["kwargs"]["accelerator"] == "nvidia-p100"
    assert '"seed": 7' in calls["source"]
    assert '"temperature": 0.3' in calls["source"]
    assert '"instruct": "speak softly"' in calls["source"]


def test_kaggle_backend_submits_voice_clone_with_embedded_reference(monkeypatch, tmp_path):
    reference = tmp_path / "voice.wav"
    reference.write_bytes(b"RIFFfake-audio")
    calls = {}

    def fake_run_python(_manager, source, **kwargs):
        calls["source"] = source
        return _wav_bytes()

    _stub_connector(monkeypatch, fake_run_python)
    response = asyncio.run(
        _make_provider().synthesize(
            TTSRequest(
                text="hello",
                voice_id="Ryan",
                extra_params={
                    "generation_mode": "voice_clone",
                    "ref_audio": str(reference),
                    "ref_text": "this is my voice",
                    "instruct": "speak calmly",
                },
            )
        )
    )

    assert response.metadata["model"] == "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    assert base64.b64encode(b"RIFFfake-audio").decode("ascii") in calls["source"]
    assert '"ref_text": "this is my voice"' in calls["source"]
    assert '"generation_mode": "voice_clone"' in calls["source"]


def test_kaggle_clone_without_reference_audio_gives_actionable_error(monkeypatch):
    _stub_connector(monkeypatch, lambda *_a, **_k: pytest.fail("must not submit"))
    with pytest.raises(TTSError, match=r"--ref-audio path/to/voice.wav"):
        asyncio.run(
            _make_provider(generation_mode="voice_clone").synthesize(
                TTSRequest(text="hello", voice_id="Ryan")
            )
        )


def test_kaggle_clone_with_missing_file_gives_actionable_error(monkeypatch, tmp_path):
    _stub_connector(monkeypatch, lambda *_a, **_k: pytest.fail("must not submit"))
    missing = tmp_path / "missing.wav"
    with pytest.raises(TTSError, match="Reference audio file not found"):
        asyncio.run(
            _make_provider(generation_mode="voice_clone").synthesize(
                TTSRequest(
                    text="hello", voice_id="Ryan",
                    extra_params={"ref_audio": str(missing)},
                )
            )
        )


def test_kaggle_clone_with_oversized_audio_gives_actionable_error(monkeypatch, tmp_path):
    import voicegenhub.providers.qwen as qwen_module

    monkeypatch.setattr(qwen_module, "_MAX_EMBEDDED_AUDIO_B64", 8)
    _stub_connector(monkeypatch, lambda *_a, **_k: pytest.fail("must not submit"))
    reference = tmp_path / "voice.wav"
    reference.write_bytes(b"RIFFfake-audio")
    with pytest.raises(TTSError, match="notebook source at 1 MB"):
        asyncio.run(
            _make_provider(generation_mode="voice_clone").synthesize(
                TTSRequest(
                    text="hello", voice_id="Ryan",
                    extra_params={"ref_audio": str(reference)},
                )
            )
        )


def test_kaggle_clone_with_incompatible_model_gives_actionable_error(monkeypatch, tmp_path):
    _stub_connector(monkeypatch, lambda *_a, **_k: pytest.fail("must not submit"))
    reference = tmp_path / "voice.wav"
    reference.write_bytes(b"RIFFfake-audio")
    with pytest.raises(TTSError, match="cannot clone voices"):
        asyncio.run(
            _make_provider(generation_mode="voice_clone").synthesize(
                TTSRequest(
                    text="hello", voice_id="Ryan",
                    extra_params={
                        "ref_audio": str(reference),
                        "model_name_or_path": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                    },
                )
            )
        )


def test_kaggle_backend_honours_per_request_mode(monkeypatch):
    calls = {}

    def fake_run_python(_manager, source, **kwargs):
        calls["source"] = source
        return _wav_bytes()

    _stub_connector(monkeypatch, fake_run_python)
    asyncio.run(
        _make_provider().synthesize(
            TTSRequest(
                text="hello",
                voice_id="Ryan",
                extra_params={"generation_mode": "voice_design", "instruct": "calm voice"},
            )
        )
    )
    assert '"generation_mode": "voice_design"' in calls["source"]


def test_kaggle_backend_rejects_unimplemented_mode(monkeypatch):
    _stub_connector(
        monkeypatch,
        lambda *_a, **_k: pytest.fail("must not submit"),
    )
    with pytest.raises(TTSError, match="Unsupported Qwen generation mode"):
        asyncio.run(
            _make_provider(generation_mode="bogus").synthesize(
                TTSRequest(text="hello", voice_id="Ryan")
            )
        )


def test_kaggle_backend_capabilities_match_remote_runner():
    provider = _make_provider()
    capabilities = asyncio.run(provider.get_capabilities())
    assert capabilities.supported_formats == [AudioFormat.WAV]
    assert capabilities.supported_sample_rates == [24000]
    assert capabilities.max_text_length == 5000
    assert provider.generation_mode == "custom_voice"


def test_qwen_kaggle_preset_uses_qwen_provider(monkeypatch):
    async def fake_initialize(_self):
        _self._initialized = True

    monkeypatch.setattr(QwenTTSProvider, "initialize", fake_initialize)
    factory = ProviderFactory()
    asyncio.run(factory.discover_provider("qwen-kaggle"))

    provider = asyncio.run(factory.create_provider("qwen-kaggle"))

    assert isinstance(provider, QwenTTSProvider)
    assert provider.backend == "kaggle"
    assert provider.name == "qwen-kaggle"


def test_no_generic_kaggle_module_in_provider_package():
    root = Path(__file__).parents[1] / "src/voicegenhub"
    assert not (root / "kaggle").exists()


def test_qwen_provider_module_has_no_eager_optional_imports():
    module_path = Path(__file__).parents[1] / "src/voicegenhub/providers/qwen.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    heavy = {"torch", "qwen_tts", "soundfile", "numpy", "kaggle_connector"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert not heavy.intersection({alias.name.split(".")[0] for alias in node.names})
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in heavy


def test_kaggle_runner_embeds_request_payload_for_upload():
    runner_code = "import json\nREQUEST_JSON = None\nrequest = json.loads(REQUEST_JSON)\n"
    embedded = _embed_request_payload(runner_code, {"text": "hello", "seed": 7})
    tree = ast.parse(embedded)
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "REQUEST_JSON"
            for target in node.targets
        )
    )
    assert json.loads(ast.literal_eval(assignment.value)) == {
        "text": "hello", "seed": 7
    }


def test_qwen_runner_supports_voice_clone_from_embedded_reference():
    runner_path = (
        Path(__file__).parents[1] / "src/voicegenhub/runners/qwen_kaggle.py"
    )
    source = runner_path.read_text(encoding="utf-8")
    assert "base64.b64decode" in source
    assert "generate_voice_clone" in source
    assert "non_streaming_mode=True" in source
    assert "tts_model_type" in source


def test_runner_templates_only_handle_provider_inference():
    runners = Path(__file__).parents[1] / "src/voicegenhub/runners"
    forbidden = ("kernels push", "kernels status", "kernels output", "datasets create")
    for path in runners.glob("*.py"):
        source = path.read_text(encoding="utf-8").lower()
        assert not any(fragment in source for fragment in forbidden), (
            f"{path.name} must not implement generic Kaggle job lifecycle"
        )


def test_cli_gpu_alias_selects_qwen_kaggle_preset(tmp_path):
    with patch("voicegenhub.cli.VoiceGenHub") as mock_tts_class:
        mock_tts = AsyncMock()
        mock_tts.generate.return_value = MagicMock(audio_data=b"fake")
        mock_tts_class.return_value = mock_tts
        result = CliRunner().invoke(
            cli,
            [
                "synthesize", "hello", "--gpu", "t4",
                "--output", str(tmp_path / "out.wav"),
            ],
        )

    assert result.exit_code == 0, result.output
    mock_tts_class.assert_called_once_with(provider="qwen-kaggle")
    call_kwargs = mock_tts.generate.call_args.kwargs
    assert call_kwargs["accelerator"] == "nvidia-t4-x2"
    assert call_kwargs["seed"] == 42


def test_cli_generation_mode_alias_forwards_clone_settings(tmp_path):
    reference = tmp_path / "voice.wav"
    reference.write_bytes(b"RIFFfake-audio")
    with patch("voicegenhub.cli.VoiceGenHub") as mock_tts_class:
        mock_tts = AsyncMock()
        mock_tts.generate.return_value = MagicMock(audio_data=b"fake")
        mock_tts_class.return_value = mock_tts
        result = CliRunner().invoke(
            cli,
            [
                "synthesize", "hello", "--provider", "qwen-kaggle",
                "--generation-mode", "voice_clone", "--ref-audio", str(reference),
                "--ref-text", "this is my voice",
                "--output", str(tmp_path / "out.wav"),
            ],
        )

    assert result.exit_code == 0, result.output
    call_kwargs = mock_tts.generate.call_args.kwargs
    assert call_kwargs["generation_mode"] == "voice_clone"
    assert call_kwargs["ref_audio"] == str(reference)
    assert call_kwargs["ref_text"] == "this is my voice"


def test_cli_local_alias_switches_preset_to_local_provider(tmp_path):
    with patch("voicegenhub.cli.VoiceGenHub") as mock_tts_class:
        mock_tts = AsyncMock()
        mock_tts.generate.return_value = MagicMock(audio_data=b"fake")
        mock_tts_class.return_value = mock_tts
        result = CliRunner().invoke(
            cli,
            [
                "synthesize", "hello", "--provider", "qwen-kaggle", "--local",
                "--output", str(tmp_path / "out.wav"),
            ],
        )

    assert result.exit_code == 0, result.output
    mock_tts_class.assert_called_once_with(provider="qwen")


def test_kaggle_batch_submits_once_and_preserves_order(monkeypatch):
    from kaggle_connector import JobManager
    calls = []

    def fake_run_batch(_manager, worker, items, **kwargs):
        calls.append(kwargs)
        assert items == ["first", "second"]
        assert '"voice": "Ryan"' in worker
        assert '"model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"' in worker
        assert "def initialize():" in worker
        assert "def process_item(state, text):" in worker
        return [_wav_bytes(0.1), _wav_bytes(0.2)], {"version": 1}

    _stub_connector(monkeypatch, lambda *_a, **_kw: pytest.fail("must use generic batch API"))
    monkeypatch.setattr(JobManager, "run_batch", fake_run_batch)
    results = asyncio.run(_make_provider().synthesize_segments(
        TTSRequest(text="first", voice_id="Ryan", language="en"), ["first", "second"]
    ))
    assert len(calls) == 1
    assert [r.duration for r in results] == pytest.approx([0.1, 0.2])
    assert [r.voice_used for r in results] == ["Ryan", "Ryan"]


def test_kaggle_batch_rejects_missing_segment(monkeypatch):
    from kaggle_connector import JobManager
    _stub_connector(monkeypatch, lambda *_a, **_kw: pytest.fail("must use generic batch API"))
    monkeypatch.setattr(JobManager, "run_batch", lambda *_a, **_kw: ([_wav_bytes()], {}))
    with pytest.raises(TTSError, match="incomplete"):
        asyncio.run(_make_provider().synthesize_segments(
            TTSRequest(text="first", voice_id="Ryan"), ["first", "second"]
        ))


def test_kaggle_batch_rejects_invalid_input_before_submission(monkeypatch):
    from kaggle_connector import JobManager
    _stub_connector(monkeypatch, lambda *_a, **_kw: pytest.fail("must not submit"))
    monkeypatch.setattr(JobManager, "run_batch", lambda *_a, **_kw: pytest.fail("must not submit"))
    with pytest.raises(ValueError):
        asyncio.run(_make_provider().synthesize_segments(
            TTSRequest(text="first", voice_id="Ryan"), ["first", ""]
        ))
