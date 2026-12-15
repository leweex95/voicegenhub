# Model-specific worker for kaggle_connector.JobManager.run_batch.
# CONFIG_JSON is supplied as data by the provider.
import json
import gc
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
        config["model"], dtype=dtype, device_map="cuda:0", attn_implementation=config.get("attention", "eager")
    )
    return {"model": model, "torch": torch, "sf": sf, "config": config, "index": 0, "wavs": None}


def _generate_native(model, torch, kwargs, texts):
    # Recover only a genuine CUDA OOM; never reuse a poisoned CUDA context.
    try:
        waves, rate = model.generate_custom_voice(**dict(kwargs, text=texts))
        if len(waves) != len(texts) or rate != 24000 or any(len(w) == 0 for w in waves):
            raise RuntimeError("Unexpected native batch audio")
        print(json.dumps({"event":"native_microbatch_completed","size":len(texts)}), flush=True)
        return list(waves), rate
    except Exception as exc:
        oom = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom is None or not isinstance(exc, oom) or len(texts) == 1:
            raise
    # Leave the exception scope before collecting cached allocations.
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps({"event":"native_microbatch_oom_split","size":len(texts)}), flush=True)
    mid = len(texts)//2
    first, rate = _generate_native(model, torch, kwargs, texts[:mid])
    second, rate2 = _generate_native(model, torch, kwargs, texts[mid:])
    if rate != rate2:
        raise RuntimeError("Inconsistent sample rate")
    return first+second, rate


def process_item(state, text):
    model, torch, sf, config = (state[k] for k in ("model", "torch", "sf", "config"))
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
    if config.get("native_batch"):
        texts = config["texts"]
        index = state["index"]
        if index >= len(texts) or text != texts[index]:
            raise RuntimeError("Native batch input ordering mismatch")
        if state["wavs"] is None:
            wavs = []
            size = config.get("native_microbatch", 4)
            for start in range(0, len(texts), size):
                chunk, rate = _generate_native(model, torch, kwargs, texts[start:start+size])
                wavs.extend(chunk)
            state["wavs"], state["rate"] = wavs, rate
        samples, rate = state["wavs"][index], state["rate"]
        state["index"] += 1
    else:
        wavs, rate = model.generate_custom_voice(**kwargs)
        if len(wavs) != 1 or len(wavs[0]) == 0 or rate != 24000:
            raise RuntimeError("Unexpected segment audio")
        samples = wavs[0]
    buffer = BytesIO()
    sf.write(buffer, samples, rate, format="WAV")
    return buffer.getvalue()
