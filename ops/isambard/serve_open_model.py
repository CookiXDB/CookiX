#!/usr/bin/env python3
"""A minimal OpenAI-compatible server for locally-held open weights.

Why this exists rather than vLLM: vLLM is not installed here and building it for
aarch64 + CUDA is an hours-long detour for what the linker actually needs — one
short completion per question, greedy, 64 tokens. transformers and the weights
are already present, so this closes the gap in ~100 lines of standard library
plus a model load.

It speaks just enough of ``/v1/chat/completions`` for
:class:`~cookix.eval.linking.OpenModelEntityLinker`, which means the linker code
is unchanged and equally happy pointing at vLLM, llama.cpp or Ollama later.

    python serve_open_model.py --model $SCRATCH/models/gpt-oss-20b --port 8000
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

log = logging.getLogger("serve")

_MODEL = None
_TOKENIZER = None
_LOCK = threading.Lock()  # one generation at a time; the GPU is the bottleneck


def load(model_path: str, dtype: str) -> tuple[object, object]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log.info("loading %s", model_path)
    tok = AutoTokenizer.from_pretrained(model_path)
    resolved = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(dtype)

    # `dtype`, not `torch_dtype` — the latter is deprecated in transformers 5.
    # `device_map` places the weights during load rather than after, which a
    # quantized checkpoint requires: MXFP4 (what gpt-oss ships as) refuses to
    # load without accelerate and cannot simply be `.to("cuda")` afterwards.
    kwargs: dict = {"dtype": resolved}
    if torch.cuda.is_available():
        kwargs["device_map"] = "cuda:0"
    else:
        # Loud, because a 20B model on CPU will look like a hang, not an error.
        log.warning("CUDA NOT AVAILABLE — generation will be unusably slow")

    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    except ImportError as exc:
        # Name the fix rather than making the reader chase a stack trace.
        raise SystemExit(
            f"model load failed: {exc}\n"
            "  A quantized checkpoint needs extra packages in the venv, e.g.\n"
            "    pip install accelerate\n"
            "  MXFP4 checkpoints (gpt-oss) require it; plain bf16 ones do not."
        ) from exc

    if torch.cuda.is_available():
        log.info("on cuda: %s", torch.cuda.get_device_name(0))
    model.eval()
    return model, tok


def generate(messages: list[dict], max_tokens: int, temperature: float) -> str:
    import torch

    assert _MODEL is not None and _TOKENIZER is not None
    text = _TOKENIZER.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _TOKENIZER(text, return_tensors="pt")
    if next(_MODEL.parameters()).is_cuda:
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with _LOCK, torch.no_grad():
        out = _MODEL.generate(
            **inputs,
            max_new_tokens=max_tokens,
            # temperature 0 means greedy; sampling would make the benchmark
            # non-reproducible, which defeats the point of running it.
            do_sample=temperature > 0.0,
            **({"temperature": temperature} if temperature > 0.0 else {}),
            pad_token_id=_TOKENIZER.eos_token_id,
        )
    generated = out[0][inputs["input_ids"].shape[-1]:]
    # Keep the special tokens so channel markers survive, then extract the answer.
    raw = _TOKENIZER.decode(generated, skip_special_tokens=False)
    return _final_channel(raw)


def _final_channel(raw: str) -> str:
    """Return the model's answer, discarding any reasoning channel.

    Reasoning models (gpt-oss and friends) emit a harmony-style transcript —
    ``<|channel|>analysis<|message|>…<|channel|>final<|message|>ANSWER`` — and
    decoding with ``skip_special_tokens=True`` silently glues the channels
    together, so the caller receives "analysisThe user wants…" instead of an
    answer. For an entity linker that is the worst possible failure: the parse
    finds no entity, falls back to the top surface candidate every time, and the
    benchmark reports a *working linker with poor accuracy* rather than a bug.

    So take the text after the last ``final`` marker when one is present, and
    otherwise strip the special tokens as before.
    """
    import re as _re

    if "<|channel|>final<|message|>" in raw:
        raw = raw.rsplit("<|channel|>final<|message|>", 1)[1]
    elif "<|start|>assistant<|message|>" in raw:
        raw = raw.rsplit("<|start|>assistant<|message|>", 1)[1]
    # Drop any trailing control tokens and any remaining marker noise.
    raw = _re.sub(r"<\|[^|>]*\|>", " ", raw)
    return raw.strip()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code: int, body: dict) -> None:
        blob = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") in ("/health", "/v1/models"):
            self._send(200, {"status": "ok", "object": "list", "data": [{"id": "local"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            reply = generate(
                payload.get("messages", []),
                int(payload.get("max_tokens", 64)),
                float(payload.get("temperature", 0.0)),
            )
        except Exception as exc:  # noqa: BLE001 - report, keep serving
            log.exception("generation failed")
            self._send(500, {"error": str(exc)})
            return
        self._send(200, {
            "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": reply}}],
        })

    def log_message(self, fmt: str, *args: object) -> None:
        return  # one line per request would drown the job log


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "auto"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[serve] %(message)s")

    global _MODEL, _TOKENIZER
    _MODEL, _TOKENIZER = load(args.model, args.dtype)

    # Warm up once, so the first benchmark question does not pay compilation.
    log.info("warmup: %r", generate([{"role": "user", "content": "Say OK."}], 8, 0.0)[:40])

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    log.info("ready on http://127.0.0.1:%d/v1", args.port)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
