"""Local language model access with a deterministic stub fallback."""
import os
import socket

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
_state = {"tok": None, "model": None, "backend": None}


def _hub_reachable():
    old = socket.getdefaulttimeout()
    try:
        socket.setdefaulttimeout(3)
        socket.gethostbyname("huggingface.co")
        return True
    except OSError:
        return False
    finally:
        socket.setdefaulttimeout(old)


def get_backend():
    """Return 'qwen' if the local model loads, otherwise 'stub'."""
    if _state["backend"] is not None:
        return _state["backend"]
    if os.environ.get("FORCE_STUB") == "1":
        _state["backend"] = "stub"
        return "stub"
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        local = not _hub_reachable()          # offline: load from the local cache only
        tok = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=local)
        try:
            model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32, local_files_only=local)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32, local_files_only=local)
        model.eval()
        _state.update(tok=tok, model=model, backend="qwen")
    except Exception as e:
        print("Local LLM not available, using the deterministic stub:", repr(e)[:200])
        _state["backend"] = "stub"
    return _state["backend"]


def generate(prompt, max_new_tokens=40):
    """Greedy decoding (do_sample=False). Only call when get_backend() == 'qwen'."""
    import torch
    tok, model = _state["tok"], _state["model"]
    messages = [{"role": "user", "content": prompt}]
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                     return_dict=True, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()