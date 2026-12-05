# Run interface for Cog
# https://cog.run/python

import asyncio
import json
import os
import shlex
import subprocess
import threading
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
VLLM_LOG = "/tmp/vllm.log"

# setup() does not block on boot: coglet does not surface setup stdout, so boot
# progress is streamed from run() instead (visible on the prediction page).
_boot_proc = None
_ready = threading.Event()


def _log_tail(lines: int = 8, chars: int = 2000) -> str:
    try:
        with open(VLLM_LOG, "rb") as f:
            data = f.read()[-chars:].decode(errors="replace")
        return "\n".join(data.splitlines()[-lines:])
    except OSError:
        return "(no vllm.log)"


def _boot_state() -> str:
    """ready | dead | waiting"""
    if _ready.is_set():
        return "ready"
    try:
        if httpx.get(f"{BASE_URL}/health", timeout=2).status_code == 200:
            _ready.set()
            return "ready"
    except Exception:
        pass
    if _boot_proc is not None and _boot_proc.poll() is not None:
        return "dead"
    return "waiting"


class Runner(BaseRunner):
    def setup(self) -> None:
        """Launch vllm; boot progress is streamed from run()."""
        global _boot_proc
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
        with open(VLLM_LOG, "ab", buffering=0) as log:
            _boot_proc = subprocess.Popen(
                cmd,
                env=dict(os.environ, HF_HUB_ENABLE_HF_TRANSFER="1"),
                stdout=log,
                stderr=log,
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

        # wait for boot, streaming progress so it is visible on the prediction page
        start = time.time()
        while (state := _boot_state()) != "ready":
            elapsed = int(time.time() - start)
            if state == "dead":
                raise RuntimeError(
                    f"vllm exited during boot (code {_boot_proc.returncode}).\n"
                    f"vllm.log tail:\n{_log_tail()}"
                )
            if elapsed > 45 * 60:
                raise RuntimeError(
                    f"vllm not ready within 45 minutes.\nvllm.log tail:\n{_log_tail()}"
                )
            yield (
                f"[boot {elapsed}s] waiting for vllm "
                f"(alive={_boot_proc is not None and _boot_proc.poll() is None})\n"
                f"{_log_tail(lines=4)}\n\n"
            )
            await asyncio.sleep(15)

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
