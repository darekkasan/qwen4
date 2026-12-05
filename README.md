# qwen4 on Replicate

Qwen4-35B-A3B (FP8) served by vLLM, packaged with Cog, built in GitHub Actions.
No local docker, no local cog, no local weights.

## How it works

- `cog.yaml` — image definition (CUDA 12.8, Python 3.12, `vllm==0.34.0`).
- `predict.py` — launches `vllm serve` on boot, proxies streaming chat completions.
- `.github/workflows/push.yml` — builds and pushes to `r8.im/darekkasan/qwen4`.

## One-time setup

1. Create the model page first (push does not create it): https://replicate.com/create
   - owner `darekkasan`, name `qwen4`, private is fine.
   - Set hardware to **H100** (80GB). FP8 weights use ~40GB VRAM + ~20GB host RAM for the n-gram table.
2. Add the token as a repo secret (paste at the prompt, it is not echoed):

```bash
gh secret set REPLICATE_API_TOKEN -R darekkasan/qwen4
```

## Push a new build

```bash
gh workflow run push-to-replicate -R darekkasan/qwen4
gh run watch -R darekkasan/qwen4
```

Or just push a commit to `main`.

## Run it

```bash
replicate run darekkasan/qwen4 -i prompt="hello"
```

Cold boot downloads ~60GB of FP8 weights from HF; first prediction is slow, keep the model warm.

## Optional overrides

- `QWEN4_MODEL` — HF repo to load (default `Qwen/Qwen4-35B-A3B-FP8`; BF16 needs >80GB).
- `VLLM_ARGS` — extra `vllm serve` flags, e.g. on Blackwell
  `--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8`.
