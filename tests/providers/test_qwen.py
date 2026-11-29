import asyncio

from voicegenhub.providers.base import TTSRequest, VoiceGender
from voicegenhub.providers.qwen import QwenTTSProvider


def test_get_voices_uses_speaker_metadata():
    provider = QwenTTSProvider()

    voices = asyncio.run(provider.get_voices())
    ryan = next(voice for voice in voices if voice.id == "Ryan")

    assert ryan.name == "Ryan"
    assert ryan.language == "en"
    assert ryan.locale == "en-US"
    assert ryan.gender is VoiceGender.MALE
    assert ryan.provider == "qwen"


def test_get_voices_filters_by_language():
    provider = QwenTTSProvider()

    voices = asyncio.run(provider.get_voices("zh"))

    assert {voice.id for voice in voices} == {
        "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric"
    }


def test_language_and_model_helpers_use_request_data():
    provider = QwenTTSProvider()
    request = TTSRequest(
        text="hello", voice_id="Ryan", language="en-US",
        extra_params={"model_name_or_path": "Qwen/Qwen3-TTS-12Hz-1.7B-Base"},
    )

    assert provider._resolve_language(request) == "english"
    assert provider._resolve_model(request) == "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    assert provider._resolve_mode(request) == "custom_voice"

    clone_request = TTSRequest(
        text="hello", voice_id="Ryan",
        extra_params={"ref_audio": "voice.wav"},
    )
    assert provider._resolve_mode(clone_request) == "voice_clone"
    assert provider._resolve_model_for_mode(clone_request, "voice_clone") == (
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    )

    params = provider._generation_params(request)
    assert params["temperature"] == 1.0
    assert params["model_name_or_path"] == "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
