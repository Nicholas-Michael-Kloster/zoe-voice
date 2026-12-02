#!/home/cowboy/security-tools/bin/python3
"""Loopback-only offline OpenAI-compatible server for cached Qwen2.5-0.5B-Instruct.

Listens strictly on 127.0.0.1:8080 so Zoe-ELIZA Gear 2 (`LocalLLMBridge`) and
Talk-with-Zoe Voice Bridge can run fully offline ($0.00 cloud tokens).
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


class LocalQwenEngine:
    def __init__(self, model_id: str = MODEL_ID) -> None:
        self.model_id = model_id
        self.lock = threading.Lock()
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, local_files_only=True, dtype=torch.float32
        )
        self.model.eval()
        self.load_seconds = round(time.time() - t0, 2)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 160,
        temperature: float = 0.65,
    ) -> dict[str, Any]:
        clean_msgs: list[dict[str, str]] = []
        for m in messages:
            role = str(m.get("role", "user")).strip() or "user"
            content = str(m.get("content", "")).strip()
            if content:
                clean_msgs.append({"role": role, "content": content})
        if not clean_msgs:
            clean_msgs = [{"role": "user", "content": "Hello"}]

        max_new = max(16, min(int(max_tokens or 160), 320))
        temp = max(0.0, min(float(temperature if temperature is not None else 0.65), 1.5))

        with self.lock:
            prompt = self.tokenizer.apply_chat_template(
                clean_msgs, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            in_len = int(inputs["input_ids"].shape[1])
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new,
                "pad_token_id": self.tokenizer.eos_token_id,
                "repetition_penalty": 1.12,
            }
            if temp > 0.05:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temp
                gen_kwargs["top_p"] = 0.9
            else:
                gen_kwargs["do_sample"] = False

            with torch.no_grad():
                out = self.model.generate(**inputs, **gen_kwargs)
            new_tokens = out[0][in_len:]
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            out_len = int(new_tokens.shape[0])

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": in_len,
                "completion_tokens": out_len,
                "total_tokens": in_len + out_len,
            },
        }


def make_handler(engine: LocalQwenEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": engine.model_id,
                        "loopback_only": True,
                        "load_seconds": engine.load_seconds,
                    },
                )
            elif path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_id,
                                "object": "model",
                                "owned_by": "local-offline",
                            }
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown path {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown path {path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 2 * 1024 * 1024:
                    self._send_json(400, {"error": "Invalid Content-Length"})
                    return
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = body.get("messages") or []
                max_tokens = body.get("max_tokens", 160)
                temperature = body.get("temperature", 0.65)
                resp = engine.chat(messages, max_tokens=max_tokens, temperature=temperature)
                self._send_json(200, resp)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Loopback offline Qwen2.5-0.5B server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("Refusing non-loopback host")
    engine = LocalQwenEngine(MODEL_ID)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(
        f"Zoe Local Qwen2.5 server ready on http://{args.host}:{args.port} "
        f"(model={engine.model_id}, loaded in {engine.load_seconds}s, offline $0.00)",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
