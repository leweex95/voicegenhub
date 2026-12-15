"""Offline cross-repository contract test: real engine, connector and worker code."""
import asyncio
import sys
import subprocess
import wave
import pytest
from pathlib import Path
from types import SimpleNamespace

from kaggle_connector import JobManager
from voicegenhub.core.engine import VoiceGenHub


@pytest.mark.parametrize('native', [False, True])
def test_engine_connector_worker_round_trip(monkeypatch, tmp_path, native):
    import kaggle_connector

    calls = []
    loads = []
    generations = []
    seeds = []
    installs = []
    torch = SimpleNamespace(
        float32="float32", float16="float16", bfloat16="bfloat16",
        cuda=SimpleNamespace(is_available=lambda: True, manual_seed_all=seeds.append),
        manual_seed=seeds.append,
        backends=SimpleNamespace(cudnn=SimpleNamespace()),
    )

    class Model:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            loads.append((name, kwargs))
            return cls()

        def generate_custom_voice(self, **kwargs):
            generations.append(kwargs)
            texts = kwargs["text"] if isinstance(kwargs["text"], list) else [kwargs["text"]]
            return [[len(t)] * 240 for t in texts], 24000

    def write_wav(buffer, samples, rate, format):
        assert format == "WAV"
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(b"".join(int(x).to_bytes(2, "little") for x in samples))

    def local_transport(manager, source, **kwargs):
        calls.append(kwargs)
        # Execute exactly the generated remote program with fake GPU/model modules.
        # Neither the connector batch API nor its decoder is mocked.
        with monkeypatch.context() as patch:
            patch.chdir(tmp_path)
            patch.setitem(sys.modules, "torch", torch)
            patch.setitem(sys.modules, "soundfile", SimpleNamespace(write=write_wav))
            patch.setitem(sys.modules, "qwen_tts", SimpleNamespace(Qwen3TTSModel=Model))
            patch.setattr(subprocess, "check_call", lambda args: installs.append(args))
            exec(compile(source, "<offline-kaggle>", "exec"), {})
            return Path(kwargs["output_file"]).read_bytes()

    monkeypatch.setattr(kaggle_connector, "get_kaggle_username", lambda: "offline")
    monkeypatch.setattr(JobManager, "run_python", local_transport)
    engine = VoiceGenHub(provider="qwen-kaggle")
    texts = ["first", "second longer"]
    result = asyncio.run(engine.generate_segments(texts, voice="Ryan", language="en", seed=7, native_batch=native, batch_attention="sdpa" if native else "eager"))
    assert len(calls) == len(loads) == len(installs) == 1
    assert calls[0]["output_file"] == "kaggle_batch_results.zip"
    assert [g["text"] for g in generations] == ([texts] if native else texts)
    assert loads[0][1]["attn_implementation"] == ("sdpa" if native else "eager")
    assert all(r.metadata["batch_mode"] == ("native" if native else "sequential") for r in result)
    assert all(g["speaker"] == "Ryan" and g["language"] == "english" for g in generations)
    assert seeds == [7] * 6
    assert len(result) == 2
    for response, text in zip(result, texts):
        assert response.voice_used == "Ryan"
        assert response.sample_rate == 24000
        assert response.duration == 0.01
        import io
        with wave.open(io.BytesIO(response.audio_data), "rb") as wav:
            assert wav.readframes(1) == len(text).to_bytes(2, "little")


def test_native_microbatch_splits_only_cuda_oom():
    from voicegenhub.runners.qwen_batch_worker import _generate_native
    class OOM(RuntimeError): pass
    calls=[]
    clears=[]
    class Model:
        def generate_custom_voice(self, **kwargs):
            texts=kwargs["text"]
            calls.append(texts)
            if len(texts)>2: raise OOM("simulated allocation failure")
            return [[len(t)] for t in texts],24000
    torch=SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=OOM,empty_cache=lambda: clears.append(1)))
    texts=["a","bb","ccc","dddd"]
    waves,rate=_generate_native(Model(),torch,{},texts)
    assert calls==[texts,texts[:2],texts[2:]]
    assert waves==[[1],[2],[3],[4]] and rate==24000 and clears==[1]


def test_native_microbatch_does_not_retry_other_errors():
    from voicegenhub.runners.qwen_batch_worker import _generate_native
    class OOM(RuntimeError): pass
    class Model:
        def generate_custom_voice(self, **kwargs):
            raise RuntimeError("device-side assert triggered")
    torch=SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=OOM,empty_cache=lambda: pytest.fail("must not retry")))
    with pytest.raises(RuntimeError,match="device-side assert"):
        _generate_native(Model(),torch,{},["a","b"])
