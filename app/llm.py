"""Local language model access with a deterministic stub fallback."""
import os

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
_state = {"tok": None, "model": None, "backend": None}


def get_backend():
    """Return 'qwen' if the local model loads, otherwise 'stub'."""
    if _state["backend"] is not None:
        return _state["backend"]
    if os.environ.get("FORCE_STUB") == "1":
        import socket
    try:
        socket.setdefaulttimeout(3)
        socket.gethostbyname("huggingface.co")
    except OSError:
        _state["backend"] = "stub"
        return "stub"
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        try:
            model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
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