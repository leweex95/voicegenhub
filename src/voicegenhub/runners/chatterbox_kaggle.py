"""Self-contained Chatterbox inference script uploaded to Kaggle.

Generic deployment, polling, cancellation, and output download are handled by
``kaggle-gpu-connector``. This template only installs the model runtime and
performs provider-specific inference.
"""

import json
import subprocess
import sys

# Kaggle's base image has CUDA-enabled PyTorch; install the same Chatterbox fork
# used by VoiceGenHub without replacing the platform's CUDA PyTorch build.
print("[voicegenhub] Installing runtime dependencies", flush=True)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "--quiet", "soundfile",
])
print("[voicegenhub] Installing Chatterbox", flush=True)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "--quiet",
    "git+https://github.com/rsxdalv/chatterbox.git@004a0214c308f544f4276e74ccf516c96c271f5b",
])
print("[voicegenhub] Chatterbox install finished; importing runtime", flush=True)

import torch  # noqa: E402
import soundfile as sf  # noqa: E402
from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: E402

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

print("[voicegenhub] Loading Chatterbox model on CUDA", flush=True)
model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
transformer_config = model.t3.tfmr.config
if getattr(transformer_config, "_attn_implementation", None) == "sdpa":
    # Chatterbox's AlignmentStreamAnalyzer requests attention weights, which
    # Transformers' SDPA implementation does not support. Match the upstream
    # Chatterbox compatibility fix before the analyzer sets output_attentions.
    transformer_config._attn_implementation = "eager"
    print("[voicegenhub] Switched Chatterbox attention from SDPA to eager", flush=True)
print("[voicegenhub] Model loaded; generating audio", flush=True)
audio = model.generate(
    request["text"],
    language_id=(request.get("language") or "en").split("-")[0],
    exaggeration=request["exaggeration"],
    cfg_weight=request["cfg_weight"],
)
audio = audio.squeeze().detach().cpu().numpy()
sf.write("voicegenhub_output.wav", audio, model.sr)
print(f"[voicegenhub] Wrote WAV on {torch.cuda.get_device_name(0)}", flush=True)
