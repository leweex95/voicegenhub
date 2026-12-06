# Model-specific worker for kaggle_connector.JobManager.run_batch.
# CONFIG_JSON is supplied as data by the provider.
import json
import subprocess
import sys
from io import BytesIO


def initialize():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet",
                           "qwen-tts==0.1.1", "soundfile"])
    import torch
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel

    config = json.loads(CONFIG_JSON)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    dtype = {"float32": torch.float32, "float16": torch.float16,
             "bfloat16": torch.bfloat16}.get(config.get("dtype"), torch.float16)
    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = Qwen3TTSModel.from_pretrained(
        config["model"], dtype=dtype, device_map="cuda:0", attn_implementation="eager"
    )
    return model, torch, sf, config


def process_item(state, text):
    model, torch, sf, config = state
    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    kwargs = {
        key: config[key] for key in ("temperature", "top_p", "top_k",
                                     "repetition_penalty", "max_new_tokens", "do_sample")
        if key in config
    }
    kwargs.update(text=text, speaker=config.get("voice") or "Ryan",
                  language=config.get("language") or "english", non_streaming_mode=True)
    if config.get("instruct"):
        kwargs["instruct"] = config["instruct"]
    wavs, rate = model.generate_custom_voice(**kwargs)
    if len(wavs) != 1 or len(wavs[0]) == 0:
        raise RuntimeError("Unexpected segment audio")
    buffer = BytesIO()
    sf.write(buffer, wavs[0], rate, format="WAV")
    return buffer.getvalue()
