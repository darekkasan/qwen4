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
        cmd = [
            "vllm", "serve", MODEL,
            "--host", "127.0.0.1",
            "--port", "8000",
            "--served-model-name", MODEL,
            "--trust-remote-code",
            "--enable-prefix-caching",
            "--max-model-len", "auto",
        ] + shlex.split(VLLM_ARGS)
        print("launching:", " ".join(cmd), flush=True)

        subprocess.Popen(
            cmd,
            env=dict(os.environ, HF_HUB_ENABLE_HF_TRANSFER="1"),
            stdout=sys.stdout,
            stderr=sys.stderr,
        )

        deadline = time.time() + 45 * 60
        while time.time() < deadline:
            try:
                if httpx.get(f"{BASE_URL}/health", timeout=2).status_code == 200:
                    print("vllm ready", flush=True)
                    return
            except Exception:
                pass
            time.sleep(5)
        raise RuntimeError("vllm did not become ready within 45 minutes")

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
