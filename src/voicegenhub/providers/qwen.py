"""Qwen 3 TTS Provider - Apache 2.0 Licensed, Multilingual, Advanced Control."""

import base64
import json
import os
import wave
import warnings
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..utils.logger import get_logger
from .base import (
    AudioFormat,
    ProviderCapabilities,
    TTSError,
    TTSProvider,
    TTSRequest,
    TTSResponse,
    Voice,
    VoiceGender,
    VoiceType,
)

# Suppress transformers warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

logger = get_logger(__name__)

# Language codes used by both the local provider and the Kaggle runner.
_LANGUAGE_MAP = {
    "en": "english",
    "zh": "chinese",
    "fr": "french",
    "de": "german",
    "it": "italian",
    "ja": "japanese",
    "ko": "korean",
    "pt": "portuguese",
    "ru": "russian",
    "es": "spanish",
}

# Speaker metadata: name -> (language, locale, gender, description).
# The model's get_supported_speakers() only returns names; this supplies the
# extra information required to build Voice objects (also used on Kaggle,
# where no local model is loaded).
_SPEAKER_META: Dict[str, tuple] = {
    "Ryan":     ("en", "en-US", VoiceGender.MALE,   "Dynamic male, strong rhythmic drive - English native"),
    "Aiden":    ("en", "en-US", VoiceGender.MALE,   "Sunny American male, clear midrange - English native"),
    "Vivian":   ("zh", "zh-CN", VoiceGender.FEMALE, "Bright, slightly edgy young female - Chinese native"),
    "Serena":   ("zh", "zh-CN", VoiceGender.FEMALE, "Warm, gentle young female - Chinese native"),
    "Uncle_Fu": ("zh", "zh-CN", VoiceGender.MALE,   "Seasoned male, low mellow timbre - Chinese native"),
    "Dylan":    ("zh", "zh-CN", VoiceGender.MALE,   "Youthful Beijing male, natural timbre - Chinese native"),
    "Eric":     ("zh", "zh-CN", VoiceGender.MALE,   "Lively Chengdu male, slightly husky - Chinese native"),
    "Ono_Anna": ("ja", "ja-JP", VoiceGender.FEMALE, "Playful female, light and nimble - Japanese native"),
    "Sohee":    ("ko", "ko-KR", VoiceGender.FEMALE, "Warm female with rich emotion - Korean native"),
}

_LOCAL_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
_REMOTE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
_CLONE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
# Reference audio is embedded in the runner source as data. Keep it small
# enough for a Kaggle notebook cell and fail with actionable guidance if not.
_MAX_EMBEDDED_AUDIO_B64 = 700_000

# Generation settings forwarded to the remote runner. Keep in sync with
# src/voicegenhub/runners/qwen_kaggle.py.
_REMOTE_GENERATION_KEYS = (
    "temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens", "do_sample"
)


def _embed_request_payload(runner_code: str, payload: Dict[str, Any]) -> str:
    """Embed a request in a remote runner template before upload."""
    marker = "REQUEST_JSON = None"
    if marker not in runner_code:
        raise TTSError("Qwen remote runner is missing its request payload marker")
    return runner_code.replace(marker, "REQUEST_JSON = " + repr(json.dumps(payload)), 1)


class QwenTTSProvider(TTSProvider):
    """Qwen 3 TTS provider with maximum configurability.

    Supports three generation modes:
    1. CustomVoice: Use predefined speaker voices
    2. VoiceDesign: Use natural language instructions to design voice
    3. VoiceClone: Clone voice from reference audio

    The provider can run locally or submit requests to a Kaggle GPU through
    ``kaggle-gpu-connector``. Optional dependencies (torch, qwen_tts, soundfile)
    are imported lazily so that the provider can be discovered without them.

    Configuration parameters:
    - backend: "local" (default) or "kaggle"
    - model_name_or_path: HuggingFace model path (default: "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
    - device: Device to use ("cuda", "cpu", or "auto")
    - dtype: Model precision ("float32", "float16", "bfloat16")
    - attn_implementation: Attention implementation ("eager", "sdpa", "flash_attention_2")
    - generation_mode: Mode to use ("custom_voice", "voice_design", "voice_clone")
    - speaker: Default speaker name for custom_voice mode
    - instruct: Default instruction for voice_design mode
    - ref_audio: Reference audio path for voice_clone mode
    - ref_text: Reference text for voice_clone mode
    - x_vector_only_mode: Use only x-vector for voice clone (bool)
    - non_streaming_mode: Use non-streaming mode (bool)
    - temperature: Sampling temperature (float)
    - top_p: Nucleus sampling parameter (float)
    - top_k: Top-k sampling parameter (int)
    - repetition_penalty: Repetition penalty (float)
    - max_new_tokens: Maximum tokens to generate (int)
    - do_sample: Whether to use sampling (bool)
    """

    def __init__(self, name: str = "qwen", config: Optional[Dict[str, Any]] = None):
        super().__init__(name, config)
        self._model = None
        self._processor = None
        self._model_loaded = False

        self.backend = str(
            self.config.get("backend")
            or os.getenv("VOICEGENHUB_QWEN_BACKEND", "local")
        ).lower()
        if self.backend not in {"local", "kaggle"}:
            raise TTSError(
                f"Unsupported Qwen backend '{self.backend}'. Use 'local' or 'kaggle'."
            )

        # Configuration with defaults
        self.model_name_or_path = self.config.get(
            "model_name_or_path", _LOCAL_MODEL
        )
        self.device = self.config.get("device", "auto")
        self.dtype_str = self.config.get("dtype", "bfloat16")
        self.attn_implementation = self.config.get("attn_implementation", "eager")
        self.generation_mode = self.config.get("generation_mode", "custom_voice")

        # Default generation parameters
        self.default_speaker = self.config.get("speaker", None)
        self.default_instruct = self.config.get("instruct", "")
        self.default_ref_audio = self.config.get("ref_audio", None)
        self.default_ref_text = self.config.get("ref_text", None)
        self.x_vector_only_mode = self.config.get("x_vector_only_mode", False)
        self.non_streaming_mode = self.config.get("non_streaming_mode", True)

        # Sampling parameters
        self.temperature = self.config.get("temperature", 1.0)
        self.top_p = self.config.get("top_p", 0.95)
        self.top_k = self.config.get("top_k", 50)
        self.repetition_penalty = self.config.get("repetition_penalty", 1.0)
        self.max_new_tokens = self.config.get("max_new_tokens", 2048)
        self.do_sample = self.config.get("do_sample", True)

    @property
    def provider_id(self) -> str:
        return "qwen"

    @property
    def provider_name(self) -> str:
        return "Qwen 3 TTS (Alibaba)"

    @property
    def display_name(self) -> str:
        return "Qwen 3 TTS"

    def get_supported_languages(self) -> List[str]:
        """Return supported language codes."""
        return list(_LANGUAGE_MAP)

    def _get_dtype(self, torch):
        """Convert dtype string to a torch dtype."""
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        return dtype_map.get(self.dtype_str, torch.float32)

    def _determine_device(self, torch):
        """Determine the device to use."""
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    async def initialize(self) -> None:
        """Initialize the Qwen TTS provider (or validate the Kaggle backend)."""
        if self.backend == "kaggle":
            self._initialize_kaggle_backend()
            return

        if self._model_loaded:
            return

        try:
            # Apply CPU compatibility patches
            try:
                from ..utils.compatibility import apply_cpu_compatibility_patches
                apply_cpu_compatibility_patches()
            except ImportError:
                pass

            import torch
            from qwen_tts import Qwen3TTSModel

            logger.info(
                "Loading Qwen 3 TTS model: %s", self.model_name_or_path,
                model=self.model_name_or_path,
            )

            device = self._determine_device(torch)
            dtype = self._get_dtype(torch)

            # qwen-tts forwards these kwargs to AutoModel.from_pretrained.
            load_kwargs = {
                "dtype": dtype,
                "attn_implementation": self.attn_implementation,
            }
            if device == "cuda":
                load_kwargs["device_map"] = "auto"

            self._model = Qwen3TTSModel.from_pretrained(
                self.model_name_or_path, **load_kwargs
            )

            if device == "cpu":
                self._model.model = self._model.model.to("cpu")

            self._model_loaded = True

            logger.info(
                "Qwen 3 TTS model loaded successfully",
                device=device,
                dtype=self.dtype_str,
                mode=self.generation_mode,
            )

        except ImportError as e:
            raise TTSError(
                "Qwen TTS not available. Install with: pip install qwen-tts",
                error_code="IMPORT_ERROR",
                provider=self.provider_id,
            ) from e
        except Exception as e:
            raise TTSError(
                f"Failed to initialize Qwen TTS: {str(e)}",
                error_code="INIT_ERROR",
                provider=self.provider_id,
            ) from e

    def _initialize_kaggle_backend(self) -> None:
        """Validate the optional remote execution backend without loading Torch."""
        try:
            from kaggle_connector import get_kaggle_username  # noqa: F401
        except ImportError as exc:
            raise TTSError(
                "Kaggle support is optional. Install VoiceGenHub with its kaggle extra."
            ) from exc
        try:
            get_kaggle_username()
        except Exception as exc:
            raise TTSError(f"Kaggle credentials are not configured: {exc}") from exc
        self._initialized = True
        logger.info("Qwen Kaggle backend initialized")

    async def get_voices(self, language: Optional[str] = None) -> List[Voice]:
        """Return Qwen3-TTS speakers, enriched with language/gender metadata.

        Speakers come from the loaded model when available, otherwise from the
        bundled metadata (which also covers the Kaggle backend, where no local
        model is loaded). Unknown speakers fall back to neutral/multilingual.
        """
        speakers: List[str] = []
        if self.generation_mode == "custom_voice" and self._model is not None:
            try:
                speakers = list(self._model.model.get_supported_speakers() or [])
            except Exception as e:
                logger.warning("Could not get speakers: %s", e)

        if not speakers:
            speakers = list(_SPEAKER_META)

        voices: List[Voice] = []
        for speaker in speakers:
            meta = _SPEAKER_META.get(speaker)
            if meta:
                lang, locale, gender, desc = meta
            else:
                lang, locale, gender, desc = (
                    "multilingual", "multilingual", VoiceGender.NEUTRAL,
                    f"{speaker} speaker",
                )
            voices.append(
                Voice(
                    id=speaker,
                    name=speaker,
                    language=lang,
                    locale=locale,
                    gender=gender,
                    voice_type=VoiceType.NEURAL,
                    provider=self.provider_id,
                    sample_rate=24000,
                    description=desc,
                )
            )

        if not voices:
            voices.append(
                Voice(
                    id="default",
                    name="Default Voice",
                    language="multilingual",
                    locale="mul",
                    gender=VoiceGender.NEUTRAL,
                    voice_type=VoiceType.NEURAL,
                    provider=self.provider_id,
                    sample_rate=24000,
                    description=f"Qwen 3 TTS {self.generation_mode} mode",
                )
            )

        if language is None:
            return voices

        lang_filter = language.lower().split("-")[0]
        filtered = [
            v for v in voices
            if v.language == lang_filter or v.locale.lower().startswith(lang_filter)
        ]
        return filtered if filtered else voices

    def _get_native_speaker_for_language(self, language: str) -> str:
        """Get native speaker for a given language."""
        native_speakers = {
            "english": "Ryan",    # Dynamic male voice, English native
            "chinese": "Serena",  # Warm, gentle female, Chinese native
            "japanese": "Ono_Anna",  # Playful female, Japanese native
            "korean": "Sohee",    # Warm female, Korean native
            "french": "Ryan",
            "german": "Ryan",
            "italian": "Ryan",
            "portuguese": "Ryan",
            "russian": "Ryan",
            "spanish": "Ryan",
        }
        return native_speakers.get(language.lower(), "Ryan")

    def _resolve_language(self, request: TTSRequest) -> str:
        """Map an ISO language code to the name Qwen expects."""
        lang_code = (request.language or "en").split("-")[0].lower()
        return _LANGUAGE_MAP.get(lang_code, "auto")

    def _resolve_model(self, request: TTSRequest) -> str:
        """Return the model to use, honouring a per-request override."""
        if request.extra_params.get("model_name_or_path"):
            return request.extra_params["model_name_or_path"]
        if self.backend == "kaggle" and self.model_name_or_path == _LOCAL_MODEL:
            return _REMOTE_MODEL
        return self.model_name_or_path

    def _resolve_mode(self, request: TTSRequest) -> str:
        """Return the generation mode, honouring a per-request override.

        Supplying reference audio without an explicit mode is treated as a
        request to clone that voice, which avoids a confusing silent ignore.
        """
        mode = request.extra_params.get("generation_mode") or self.generation_mode
        has_reference = bool(
            request.extra_params.get("ref_audio")
            or request.extra_params.get("audio_prompt_path")
            or self.default_ref_audio
        )
        if has_reference and mode == "custom_voice":
            logger.info("Reference audio supplied; using voice_clone mode")
            return "voice_clone"
        return mode

    @staticmethod
    def _resolve_ref_audio(request: TTSRequest, default_ref_audio: Optional[str]) -> Optional[str]:
        """Return the reference audio path, accepting the Chatterbox alias."""
        return (
            request.extra_params.get("ref_audio")
            or request.extra_params.get("audio_prompt_path")
            or default_ref_audio
        )

    def _resolve_model_for_mode(self, request: TTSRequest, mode: str) -> str:
        """Return a model that supports the requested mode.

        Voice cloning requires a Qwen3-TTS Base model. When the caller did not
        pick a model explicitly we switch to the Base model automatically; an
        explicit incompatible model produces an actionable error instead.
        """
        explicit_model = request.extra_params.get("model_name_or_path")
        model = self._resolve_model(request)
        if mode != "voice_clone" or "Base" in model:
            return model
        if explicit_model:
            raise TTSError(
                f"Model '{explicit_model}' cannot clone voices. Voice cloning needs a "
                "Qwen3-TTS Base model, e.g. Qwen/Qwen3-TTS-12Hz-1.7B-Base. "
                "Retry without --model or pass --model Qwen/Qwen3-TTS-12Hz-1.7B-Base.",
                error_code="INVALID_MODEL",
                provider=self.provider_id,
            )
        logger.info("Voice cloning selected; using %s", _CLONE_MODEL)
        return _CLONE_MODEL

    def _generation_params(self, request: TTSRequest) -> Dict[str, Any]:
        """Merge default sampling parameters with per-request overrides."""
        params: Dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
        }
        params.update(request.extra_params)
        return params

    @staticmethod
    def _pin_seed(seed: Any, torch) -> None:
        """Pin torch seeds for reproducible generation."""
        seed = int(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        logger.info("Pinned random seed: %s", seed)

    async def synthesize(self, request: TTSRequest) -> TTSResponse:
        """Synthesize speech using Qwen TTS."""
        if self.backend == "kaggle":
            if not self._initialized:
                await self.initialize()
            return await self._synthesize_kaggle(request)

        # Resolve mode and model before loading: a per-request model override
        # (or automatic Base model selection for cloning) requires a reload.
        mode = self._resolve_mode(request)
        target_model = self._resolve_model_for_mode(request, mode)
        if target_model != self.model_name_or_path:
            if self._model_loaded:
                await self.cleanup()
            self.model_name_or_path = target_model
        await self.initialize()

        if mode == "voice_clone":
            ref_audio_path = self._resolve_ref_audio(request, self.default_ref_audio)
            if not ref_audio_path:
                raise TTSError(
                    "Voice cloning needs a reference audio file. Retry with "
                    "--ref-audio path/to/voice.wav (optionally --ref-text transcript) "
                    "and --generation-mode voice_clone.",
                    error_code="MISSING_PARAM",
                    provider=self.provider_id,
                )
            if not Path(ref_audio_path).expanduser().is_file():
                raise TTSError(
                    f"Reference audio file not found: {ref_audio_path}. "
                    "Pass an existing WAV file with --ref-audio path/to/voice.wav.",
                    error_code="MISSING_PARAM",
                    provider=self.provider_id,
                )

        try:
            import numpy as np
            import soundfile as sf
            import torch

            language = self._resolve_language(request)
            logger.info("Using language: %s (from code: %s)", language, request.language)

            generate_kwargs = self._generation_params(request)
            generate_kwargs.pop("model_name_or_path", None)
            generate_kwargs.pop("generation_mode", None)
            seed = generate_kwargs.pop("seed", None)
            if seed is not None:
                self._pin_seed(seed, torch)

            if mode == "custom_voice":
                speaker = generate_kwargs.pop(
                    "speaker", self.default_speaker or request.voice_id
                )
                if not speaker or speaker == "default":
                    speaker = self._get_native_speaker_for_language(language)
                    logger.info("Auto-selected native speaker '%s'", speaker)
                instruct = generate_kwargs.pop("instruct", self.default_instruct)
                wavs, sample_rate = self._model.generate_custom_voice(
                    text=request.text,
                    speaker=speaker,
                    language=language,
                    instruct=instruct,
                    non_streaming_mode=self.non_streaming_mode,
                    **generate_kwargs,
                )

            elif mode == "voice_design":
                instruct = generate_kwargs.pop("instruct", self.default_instruct)
                if not instruct:
                    raise TTSError(
                        "VoiceDesign mode requires 'instruct' parameter",
                        error_code="MISSING_PARAM",
                        provider=self.provider_id,
                    )
                wavs, sample_rate = self._model.generate_voice_design(
                    text=request.text,
                    instruct=instruct,
                    language=language,
                    non_streaming_mode=self.non_streaming_mode,
                    **generate_kwargs,
                )

            elif mode == "voice_clone":
                audio_prompt_alias = generate_kwargs.pop("audio_prompt_path", None)
                ref_audio = (
                    generate_kwargs.pop("ref_audio", self.default_ref_audio)
                    or audio_prompt_alias
                )
                ref_text = generate_kwargs.pop("ref_text", self.default_ref_text)
                x_vector_only = generate_kwargs.pop(
                    "x_vector_only_mode", self.x_vector_only_mode
                )
                instruct = generate_kwargs.pop("instruct", self.default_instruct)
                clone_kwargs = dict(
                    text=request.text,
                    language=language,
                    ref_audio=ref_audio,
                    ref_text=ref_text,
                    x_vector_only_mode=x_vector_only,
                    non_streaming_mode=self.non_streaming_mode,
                    **generate_kwargs,
                )
                if instruct:
                    clone_kwargs["instruct"] = instruct
                    logger.info("Voice clone + instruct: '%s'", instruct)
                wavs, sample_rate = self._model.generate_voice_clone(**clone_kwargs)

            else:
                raise TTSError(
                    f"Unknown generation mode: {mode}",
                    error_code="INVALID_MODE",
                    provider=self.provider_id,
                )

            wav = np.clip(wavs[0], -1.0, 1.0)
            buffer = BytesIO()
            sf.write(buffer, (wav * 32767).astype(np.int16), sample_rate, format="WAV")

            return TTSResponse(
                audio_data=buffer.getvalue(),
                format=AudioFormat.WAV,
                sample_rate=sample_rate,
                duration=len(wav) / sample_rate,
                voice_used=request.voice_id,
                metadata={
                    "provider": self.provider_id,
                    "model": self.model_name_or_path,
                    "generation_mode": mode,
                    "language": language,
                },
            )

        except Exception as e:
            raise TTSError(
                f"Qwen TTS synthesis failed: {str(e)}",
                error_code="SYNTHESIS_ERROR",
                provider=self.provider_id,
            ) from e

    async def synthesize_segments(self, request: TTSRequest, texts: List[str]) -> List[TTSResponse]:
        """Generate a homogeneous custom-voice batch on a single Kaggle job."""
        if self.backend != "kaggle" or self._resolve_mode(request) != "custom_voice":
            raise TTSError("Segment batching requires the Qwen Kaggle custom-voice backend")
        if not 1 <= len(texts) <= 8 or any(not isinstance(t, str) or not t.strip() or len(t) > 5000 for t in texts):
            raise ValueError("Provide 1–8 nonempty segments of at most 5000 characters")
        if not self._initialized:
            await self.initialize()
        return await self._synthesize_kaggle(request, texts=texts)

    async def _synthesize_kaggle(self, request: TTSRequest, *, texts: Optional[List[str]] = None) -> TTSResponse | List[TTSResponse]:
        """Adapt a Qwen request to the generic Kaggle connector API."""
        import asyncio

        from kaggle_connector import JobManager, get_kaggle_username

        mode = self._resolve_mode(request)
        if mode not in {"custom_voice", "voice_design", "voice_clone"}:
            raise TTSError(
                f"Unsupported Qwen generation mode on Kaggle: {mode}. "
                "Use --generation-mode custom_voice, voice_design or voice_clone.",
                error_code="INVALID_MODE",
                provider=self.provider_id,
            )

        language = self._resolve_language(request)
        params = self._generation_params(request)
        payload: Dict[str, Any] = {
            "text": request.text,
            "voice": request.voice_id,
            "language": language,
            "instruct": params.get("instruct", self.default_instruct),
            "model": self._resolve_model_for_mode(request, mode),
            "dtype": str(
                self.config.get("kaggle_dtype")
                or os.getenv("VOICEGENHUB_QWEN_KAGGLE_DTYPE", "float16")
            ),
            "generation_mode": mode,
            "seed": params.get("seed", 42),
        }
        for key in _REMOTE_GENERATION_KEYS:
            if params.get(key) is not None:
                payload[key] = params[key]

        if mode == "voice_clone":
            ref_audio_path = self._resolve_ref_audio(request, self.default_ref_audio)
            if not ref_audio_path:
                raise TTSError(
                    "Voice cloning needs a reference audio file. Retry with "
                    "--ref-audio path/to/voice.wav (optionally --ref-text transcript) "
                    "and --generation-mode voice_clone on the qwen-kaggle provider.",
                    error_code="MISSING_PARAM",
                    provider=self.provider_id,
                )
            reference = Path(ref_audio_path).expanduser()
            if not reference.is_file():
                raise TTSError(
                    f"Reference audio file not found: {reference}. "
                    "Pass an existing WAV file with --ref-audio path/to/voice.wav.",
                    error_code="MISSING_PARAM",
                    provider=self.provider_id,
                )
            encoded = base64.b64encode(reference.read_bytes()).decode("ascii")
            if len(encoded) > _MAX_EMBEDDED_AUDIO_B64:
                raise TTSError(
                    f"Reference audio is too large to send to Kaggle "
                    f"({len(encoded) / 1_000_000:.1f} MB encoded; limit is "
                    f"{_MAX_EMBEDDED_AUDIO_B64 / 1_000_000:.1f} MB because Kaggle "
                    "caps notebook source at 1 MB). Use a short 3-10 second WAV "
                    "clip or run locally with --provider qwen.",
                    error_code="INVALID_PARAM",
                    provider=self.provider_id,
                )
            payload["ref_audio_base64"] = encoded
            payload["ref_audio_suffix"] = reference.suffix or ".wav"
            payload["ref_text"] = params.get("ref_text", self.default_ref_text) or ""
            payload["x_vector_only_mode"] = bool(
                params.get("x_vector_only_mode", self.x_vector_only_mode)
            )

        username = get_kaggle_username()
        default_kernel_id = self.config.get("kernel_id") or os.getenv(
            "VOICEGENHUB_QWEN_KERNEL_ID", f"{username}/voicegenhub-qwen"
        )
        configured_kernel_ids = self.config.get("kernel_ids") or os.getenv(
            "VOICEGENHUB_QWEN_KERNEL_IDS", ""
        )
        if isinstance(configured_kernel_ids, str):
            configured_kernel_ids = configured_kernel_ids.split(",")
        kernel_ids = list(dict.fromkeys(
            [default_kernel_id]
            + [kernel_id.strip() for kernel_id in configured_kernel_ids if kernel_id.strip()]
        ))

        runner_path = Path(__file__).parents[1] / "runners" / "qwen_kaggle.py"
        runner_code = _embed_request_payload(
            runner_path.read_text(encoding="utf-8"), payload
        )
        accelerator = params.get("accelerator") or self.config.get("accelerator") or os.getenv(
            "VOICEGENHUB_KAGGLE_ACCELERATOR", "nvidia-t4-x2"
        )
        manager = JobManager()
        job_options = dict(
            kernel_ids=kernel_ids,
            accelerator=accelerator,
            queued_timeout_seconds=max(60, int(self.config.get("queued_timeout_seconds", 300))),
            max_attempts=max(1, int(self.config.get("max_queued_attempts", 3))),
            poll_interval_seconds=max(1, int(self.config.get("poll_interval_seconds", 15))),
        )
        if texts is None:
            audio = await asyncio.to_thread(
                manager.run_python, runner_code, output_file="voicegenhub_output.wav", **job_options
            )
        else:
            # The connector owns transport, ordering, checksums and job lifecycle.
            batch_config = {key: value for key, value in payload.items() if key != "text"}
            # Keep the existing sequential-reuse mode as the default. Native list
            # generation is explicitly requested and bounded to four segments.
            native_batch = params.get("native_batch", False)
            attention = params.get("batch_attention", "eager")
            if not isinstance(native_batch, bool) or attention not in {"eager", "sdpa"}:
                raise ValueError("Invalid batch inference configuration")
            if native_batch and len(texts) > 4:
                raise ValueError("Native Qwen batching supports at most four segments")
            microbatch = params.get("native_microbatch", 4)
            if type(microbatch) is not int or not 1 <= microbatch <= 4:
                raise ValueError("Invalid native microbatch size")
            batch_config.update(native_batch=native_batch, attention=attention, native_microbatch=microbatch)
            if native_batch:
                batch_config["texts"] = texts
            worker = (runner_path.parent / "qwen_batch_worker.py").read_text(encoding="utf-8")
            worker = "CONFIG_JSON = " + repr(json.dumps(batch_config)) + "\n" + worker
            segments, manifest = await asyncio.to_thread(
                manager.run_batch, worker, texts, **job_options
            )
            if len(segments) != len(texts):
                raise TTSError("Kaggle returned an incomplete segment batch")

        def response(wav: bytes) -> TTSResponse:
            try:
                with wave.open(BytesIO(wav), "rb") as wav_file:
                    rate = wav_file.getframerate()
                    duration = wav_file.getnframes() / rate
                    if duration <= 0:
                        raise ValueError("Empty segment")
            except (wave.Error, EOFError, ValueError) as exc:
                raise TTSError(f"Kaggle returned invalid WAV audio: {exc}") from exc
            return TTSResponse(
                audio_data=wav,
                format=AudioFormat.WAV,
                sample_rate=rate,
                duration=duration,
                voice_used=request.voice_id,
                metadata={
                    "provider": self.provider_id,
                    "execution": "kaggle",
                    "model": payload["model"],
                    "generation_mode": mode,
                    "language": language,
                    "accelerator": accelerator,
                    **({"batch_mode": "native" if native_batch else "sequential",
                        "attention": attention, "batch_size": len(texts), "requested_microbatch": microbatch} if texts is not None else {}),
                },
            )

        if texts is None:
            return response(audio)
        return [response(wav) for wav in segments]

    async def get_capabilities(self) -> ProviderCapabilities:
        """Get provider capabilities for the active backend."""
        return ProviderCapabilities(
            supports_ssml=False,
            supports_emotions=True,  # Via instruct parameter
            supports_styles=True,    # Via instruct parameter
            supports_speed_control=False,
            supports_pitch_control=False,
            supports_volume_control=False,
            supports_streaming=False,
            max_text_length=5000,
            rate_limit_per_minute=60,
            supported_formats=[AudioFormat.WAV],
            supported_sample_rates=[24000],
            supported_languages=self.get_supported_languages(),
        )

    async def cleanup(self) -> None:
        """Clean up resources."""
        if self._model is not None:
            self._model = None
            self._model_loaded = False

            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

            logger.info("Qwen TTS provider cleaned up")
