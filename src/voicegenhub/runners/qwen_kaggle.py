"""Self-contained Qwen3-TTS inference script uploaded to Kaggle.

Generic deployment, polling, cancellation, and output download are handled by
``kaggle-gpu-connector``. This template only installs the model runtime and
performs provider-specific inference.
"""

import base64
import json
import subprocess
import sys

# Kaggle's base image already provides CUDA-enabled PyTorch; installing the
# pinned qwen-tts release brings its matching transformers/accelerate stack.
print("[voicegenhub] Installing runtime dependencies", flush=True)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "--quiet", "qwen-tts==0.1.1", "soundfile",
])
print("[voicegenhub] Qwen3-TTS install finished; importing runtime", flush=True)

import torch  # noqa: E402
import soundfile as sf  # noqa: E402
from qwen_tts import Qwen3TTSModel  # noqa: E402

REQUEST_JSON = None  # Replaced with the per-request payload before Kaggle upload.
request = json.loads(REQUEST_JSON)
print(
    f"[voicegenhub] Runtime ready: torch={torch.__version__}, "
    f"cuda_build={torch.version.cuda}, cuda_available={torch.cuda.is_available()}, "
    f"gpu_count={torch.cuda.device_count()}",
    flush=True,
)
if not torch.cuda.is_available():
    raise RuntimeError("Kaggle runner cannot access CUDA; GPU audio generation is unavailable")

dtype_map = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
dtype = dtype_map.get(request.get("dtype", "float16"), torch.float16)
seed = int(request.get("seed", 42))
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

mode = request.get("generation_mode", "custom_voice")
if mode not in {"custom_voice", "voice_design", "voice_clone"}:
    raise RuntimeError(
        f"Qwen Kaggle runner does not support generation mode '{mode}'; "
        "use custom_voice, voice_design or voice_clone"
    )

# Reference audio travels with the request as base64 data (not as a generic
# Kaggle dataset upload), so it is written to the working directory here.
ref_audio_path = ""
if request.get("ref_audio_base64"):
    suffix = request.get("ref_audio_suffix") or ".wav"
    if not suffix.startswith(".") or not suffix.lstrip(".").isalnum():
        suffix = ".wav"
    ref_audio_path = "/kaggle/working/voicegenhub_ref_audio" + suffix
    with open(ref_audio_path, "wb") as ref_file:
        ref_file.write(base64.b64decode(request["ref_audio_base64"]))
    print(f"[voicegenhub] Wrote reference audio to {ref_audio_path}", flush=True)

generate_kwargs = {
    key: request[key]
    for key in (
        "temperature", "top_p", "top_k", "repetition_penalty",
        "max_new_tokens", "do_sample",
    )
    if key in request
}

print(f"[voicegenhub] Loading {request['model']} on {torch.cuda.get_device_name(0)}", flush=True)
model = Qwen3TTSModel.from_pretrained(
    request["model"],
    dtype=dtype,
    device_map="cuda:0",
    attn_implementation="eager",
)
if mode == "voice_clone":
    model_type = getattr(model.model, "tts_model_type", "unknown")
    if model_type != "base":
        raise RuntimeError(
            f"Voice cloning requires a Qwen3-TTS Base model, but '{request['model']}' "
            f"is a '{model_type}' model. Re-run with "
            "--model Qwen/Qwen3-TTS-12Hz-1.7B-Base."
        )
    if not ref_audio_path:
        raise RuntimeError(
            "Voice cloning requires reference audio. Re-run with "
            "--ref-audio path/to/voice.wav."
        )

# Batch only homogeneous custom-voice requests. Reset the random seed for each
# independent segment, matching the single-request inference contract.
if "texts" in request:
    from io import BytesIO
    from zipfile import ZipFile, ZIP_STORED

    texts = request["texts"]
    if mode != "custom_voice" or not isinstance(texts, list) or not 1 <= len(texts) <= 8:
        raise ValueError("Invalid custom-voice segment batch")
    if any(not isinstance(text, str) or not text.strip() or len(text) > 5000 for text in texts):
        raise ValueError("Invalid segment text")
    with ZipFile("voicegenhub_segments.zip", "w", compression=ZIP_STORED) as archive:
        for index, text in enumerate(texts):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            kwargs = dict(
                text=text, speaker=request.get("voice") or "Ryan",
                language=request.get("language") or "english",
                non_streaming_mode=True, **generate_kwargs,
            )
            if request.get("instruct"):
                kwargs["instruct"] = request["instruct"]
            wavs, rate = model.generate_custom_voice(**kwargs)
            if len(wavs) != 1 or len(wavs[0]) == 0:
                raise RuntimeError("Unexpected segment audio")
            buffer = BytesIO()
            sf.write(buffer, wavs[0], rate, format="WAV")
            archive.writestr(f"segment-{index:03d}.wav", buffer.getvalue())
            print(f"[voicegenhub] Finished segment {index + 1}/{len(texts)}", flush=True)
else:
    print("[voicegenhub] Model loaded; generating audio", flush=True)

    language = request.get("language") or "english"
    instruct = request.get("instruct") or ""
    if mode == "voice_design":
        if not instruct:
            raise RuntimeError("VoiceDesign generation requires an instruct string")
        wavs, sample_rate = model.generate_voice_design(
            text=request["text"],
            instruct=instruct,
            language=language,
            non_streaming_mode=True,
            **generate_kwargs,
        )
    elif mode == "voice_clone":
        clone_kwargs = dict(
            text=request["text"],
            language=language,
            ref_audio=ref_audio_path,
            x_vector_only_mode=bool(request.get("x_vector_only_mode", False)),
            # The default simulates streaming and never terminates for a single
            # non-streaming call, which produces runaway audio.
            non_streaming_mode=True,
            **generate_kwargs,
        )
        ref_text = (request.get("ref_text") or "").rstrip(". ").rstrip("…").rstrip(".")
        if ref_text:
            clone_kwargs["ref_text"] = ref_text
        if instruct:
            clone_kwargs["instruct"] = instruct
        try:
            wavs, sample_rate = model.generate_voice_clone(**clone_kwargs)
        except TypeError as exc:
            if "instruct" in str(exc) and "instruct" in clone_kwargs:
                print(f"[voicegenhub] instruct unsupported in clone mode: {exc}", flush=True)
                del clone_kwargs["instruct"]
                wavs, sample_rate = model.generate_voice_clone(**clone_kwargs)
            else:
                raise
    else:
        custom_kwargs = dict(
            text=request["text"],
            speaker=request.get("voice") or "Ryan",
            language=language,
            non_streaming_mode=True,
            **generate_kwargs,
        )
        if instruct:
            custom_kwargs["instruct"] = instruct
        wavs, sample_rate = model.generate_custom_voice(**custom_kwargs)

    sf.write("voicegenhub_output.wav", wavs[0], sample_rate)
    print(f"[voicegenhub] Wrote WAV at {sample_rate} Hz", flush=True)
