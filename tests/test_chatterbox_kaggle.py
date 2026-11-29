import ast
import asyncio
import io
import json
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from voicegenhub.providers.base import AudioFormat, TTSRequest, TTSError
from voicegenhub.providers.chatterbox import ChatterboxProvider, _embed_request_payload
from voicegenhub.providers.factory import ProviderFactory


def _wav_bytes(duration: float = 0.1, sample_rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(b"\0\0" * int(sample_rate * duration))
    return buffer.getvalue()


def test_kaggle_backend_returns_remote_audio_without_local_model(monkeypatch):
    import kaggle_connector

    provider = ChatterboxProvider(config={"backend": "kaggle"})
    provider._initialized = True
    calls = {}

    def fake_run_python(_manager, source, **kwargs):
        calls["source"] = source
        calls["kwargs"] = kwargs
        return _wav_bytes()

    monkeypatch.setattr(
        kaggle_connector, "get_kaggle_username", lambda: "user", raising=False
    )
    monkeypatch.setattr(
        kaggle_connector.JobManager, "run_python", fake_run_python, raising=False
    )

    response = asyncio.run(
        provider.synthesize(TTSRequest(text="hello", voice_id="chatterbox-default"))
    )

    assert response.audio_data.startswith(b"RIFF")
    assert response.sample_rate == 24000
    assert response.duration == pytest.approx(0.1)
    assert response.metadata["execution"] == "kaggle"
    assert calls["kwargs"]["kernel_ids"] == ["user/voicegenhub-chatterbox"]
    assert calls["kwargs"]["output_file"] == "voicegenhub_output.wav"
    assert '"text": "hello"' in calls["source"]


def test_kaggle_backend_uses_connector_run_python_contract(monkeypatch):
    import kaggle_connector
    import kaggle_connector.jobs as connector_jobs

    def fake_cli(args, timeout=30, input_text=None, env=None):
        stdout = ""
        if args[:2] == ["kernels", "status"]:
            stdout = 'user/kernel has status "KernelWorkerStatus.COMPLETE"'
        elif args[:2] == ["kernels", "output"]:
            destination = Path(args[args.index("-p") + 1])
            (destination / "voicegenhub_output.wav").write_bytes(_wav_bytes())
        elif args[:2] != ["kernels", "push"]:
            pytest.fail(f"unexpected Kaggle CLI call: {args}")
        return subprocess.CompletedProcess(args, 0, stdout, "")

    monkeypatch.setattr(kaggle_connector, "get_kaggle_username", lambda: "user")
    monkeypatch.setattr(connector_jobs, "get_kaggle_username", lambda: "user")
    monkeypatch.setattr(connector_jobs, "run_kaggle_cli", fake_cli)

    provider = ChatterboxProvider(config={"backend": "kaggle"})
    provider._initialized = True
    response = asyncio.run(
        provider.synthesize(
            TTSRequest(text="hello", voice_id="chatterbox-default")
        )
    )

    assert response.audio_data.startswith(b"RIFF")
    assert response.sample_rate == 24000
    assert response.duration == pytest.approx(0.1)


def test_kaggle_backend_rejects_unsupported_language_before_submission(monkeypatch):
    import kaggle_connector

    provider = ChatterboxProvider(config={"backend": "kaggle"})
    provider._initialized = True
    monkeypatch.setattr(
        kaggle_connector, "get_kaggle_username", lambda: "user", raising=False
    )
    monkeypatch.setattr(
        kaggle_connector.JobManager,
        "run_python",
        lambda *_args, **_kwargs: pytest.fail("must not submit"),
        raising=False,
    )

    with pytest.raises(TTSError, match="does not support language"):
        asyncio.run(
            provider.synthesize(
                TTSRequest(text="hello", voice_id="chatterbox-hu", language="hu")
            )
        )


def test_kaggle_backend_rejects_unimplemented_voice_cloning(monkeypatch):
    import kaggle_connector

    provider = ChatterboxProvider(config={"backend": "kaggle"})
    provider._initialized = True
    monkeypatch.setattr(
        kaggle_connector, "get_kaggle_username", lambda: "user", raising=False
    )
    monkeypatch.setattr(
        kaggle_connector.JobManager,
        "run_python",
        lambda *_args, **_kwargs: pytest.fail("must not submit"),
        raising=False,
    )

    with pytest.raises(TTSError, match="not yet supported on Kaggle"):
        asyncio.run(
            provider.synthesize(
                TTSRequest(
                    text="hello",
                    voice_id="chatterbox-default",
                    extra_params={"audio_prompt_path": "voice.wav"},
                )
            )
        )


def test_kaggle_backend_capabilities_match_remote_runner():
    provider = ChatterboxProvider(config={"backend": "kaggle"})

    capabilities = asyncio.run(provider.get_capabilities())

    assert capabilities.supports_speed_control is False
    assert capabilities.supported_formats == [AudioFormat.WAV]
    assert capabilities.supported_sample_rates == [24000]


def test_chatterbox_kaggle_preset_uses_chatterbox_provider(monkeypatch):
    async def fake_initialize(_self):
        _self._initialized = True

    monkeypatch.setattr(ChatterboxProvider, "initialize", fake_initialize)
    factory = ProviderFactory()
    asyncio.run(factory.discover_provider("chatterbox-kaggle"))

    provider = asyncio.run(factory.create_provider("chatterbox-kaggle"))

    assert isinstance(provider, ChatterboxProvider)
    assert provider.backend == "kaggle"
    assert provider.name == "chatterbox-kaggle"


def test_provider_directory_contains_no_kaggle_specific_modules():
    provider_dir = Path(__file__).parents[1] / "src/voicegenhub/providers"
    module_names = {path.name for path in provider_dir.glob("*.py")}

    assert not any("kaggle" in name for name in module_names)


def test_kaggle_runner_embeds_request_payload_for_upload():
    runner_code = "import json\nREQUEST_JSON = None\nrequest = json.loads(REQUEST_JSON)\n"
    embedded = _embed_request_payload(runner_code, {"text": "hello", "cfg_weight": 0.5})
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
        "text": "hello",
        "cfg_weight": 0.5,
    }


def test_kaggle_runner_switches_sdpa_to_eager_before_inference():
    runner_path = (
        Path(__file__).parents[1]
        / "src/voicegenhub/runners/chatterbox_kaggle.py"
    )
    tree = ast.parse(runner_path.read_text(encoding="utf-8"))
    transformer_config = SimpleNamespace(_attn_implementation="sdpa")

    switch = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and any(
            isinstance(value, ast.Constant) and value.value == "sdpa"
            for value in node.test.comparators
        )
    )
    namespace = {"transformer_config": transformer_config, "getattr": getattr}
    exec(
        compile(ast.Module(body=[switch], type_ignores=[]), str(runner_path), "exec"),
        namespace,
    )

    assert transformer_config._attn_implementation == "eager"
