# Run interface for Cog
# https://cog.run/python

import json
import os
import shlex
import subprocess
import sys
import time

import httpx
from cog import AsyncConcatenateIterator, BaseRunner, Input, concurrent, streaming

# Weights are managed by cog (see `weights` in cog.yaml): Replicate mounts them
# at /src/weights at boot. Override with a HF repo id to fall back to downloading.
MODEL = os.environ.get("QWEN4_MODEL", "/src/weights")
# Extra `vllm serve` flags, e.g. on Blackwell:
#   --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8
VLLM_ARGS = os.environ.get("VLLM_ARGS", "")
BASE_URL = "http://127.0.0.1:8000"


class Runner(BaseRunner):
    def setup(self) -> None:
        """Load the model into memory to make running multiple requests efficient"""
        if not os.path.isdir(MODEL) or not os.listdir(MODEL):
            src = sorted(os.listdir("/src")) if os.path.isdir("/src") else []
            raise RuntimeError(
                f"weights dir {MODEL!r} missing or empty; /src contains: {src}"
            )

        cmd = [
            "vllm", "serve", MODEL,
            "--host", "127.0.0.1",
            "--port", "8000",
            "--served-model-name", MODEL,
            "--trust-remote-code",
            "--enable-prefix-caching",
            "--max-model-len", "auto",
            # recipe: speeds up startup on NVIDIA; remove for best prefill speed
            "--disable-flashinfer-autotune",
        ] + shlex.split(VLLM_ARGS)
        print("launching:", " ".join(cmd), flush=True)

        # vllm logs heavily; a dead stdout pipe would block it, so log to a file
        with open("/tmp/vllm.log", "ab", buffering=0) as log:
            proc = subprocess.Popen(
                cmd,
                env=dict(os.environ, HF_HUB_ENABLE_HF_TRANSFER="1"),
                stdout=log,
                stderr=log,
            )

        def log_tail(n=6000):
            try:
                with open("/tmp/vllm.log", "rb") as f:
                    return f.read()[-n:].decode(errors="replace")
            except OSError:
                return "(no vllm.log)"

        deadline = time.time() + 45 * 60
        while time.time() < deadline:
            code = proc.poll()
            if code is not None:
                raise RuntimeError(
                    f"vllm exited with code {code} during startup.\nLog tail:\n{log_tail()}"
                )
            try:
                if httpx.get(f"{BASE_URL}/health", timeout=2).status_code == 200:
                    print("vllm ready", flush=True)
                    return
            except Exception:
                pass
            time.sleep(5)
        raise RuntimeError(
            f"vllm not ready within 45 minutes.\nLog tail:\n{log_tail()}"
        )

    @streaming
    @concurrent(max=8)
    async def run(
        self,
        prompt: str = Input(description="User prompt."),
        system_prompt: str = Input(default="", description="Optional system prompt."),
        reasoning_effort: str = Input(
            default="high",
            description="Thinking budget. 'none' disables thinking.",
            choices=["xhigh", "high", "low", "none"],
        ),
        max_tokens: int = Input(default=4096, ge=1, le=32768),
        temperature: float = Input(default=1.0, ge=0.0, le=2.0),
        top_p: float = Input(default=0.95, ge=0.0, le=1.0),
    ) -> AsyncConcatenateIterator[str]:
        """Run the model on a single input"""
        messages = [{"role": "user", "content": prompt}]
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})

        payload = {
            "model": MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": 20,
            "reasoning_effort": reasoning_effort,
            "stream": True,
        }

        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST", f"{BASE_URL}/v1/chat/completions", json=payload
            ) as res:
                if res.status_code != 200:
                    body = (await res.aread()).decode()
                    raise RuntimeError(f"vllm error {res.status_code}: {body}")
                async for line in res.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    delta = json.loads(data)["choices"][0]["delta"]
                    # the qwen4 reasoning parser puts thinking in reasoning_content
                    for key in ("reasoning_content", "content"):
                        chunk = delta.get(key)
                        if chunk:
                            yield chunk
