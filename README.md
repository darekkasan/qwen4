# qwen4 on Replicate

Qwen4-35B-A3B (FP8) served by vLLM, packaged with Cog, built in GitHub Actions.
Generated with `cog init`, then patched: `cog.yaml` (GPU/CUDA/python), `requirements.txt` (vllm),
`run.py` (vllm server + streaming proxy), `.github/workflows/push.yaml` (dead `setup-cog` action replaced).

## One-time setup

1. Create the model page first — `cog push` does not create it: https://replicate.com/create
   - owner `darekkasan`, name `qwen4`, private is fine.
   - Hardware: **H100** (80GB). FP8 weights take ~40GB VRAM + ~20GB host RAM for the n-gram table.
2. Add the token as a repo secret (paste at the prompt, not echoed):

```bash
gh secret set REPLICATE_CLI_AUTH_TOKEN -R darekkasan/qwen4
```

## Build and push

```bash
gh workflow run "Push to Replicate" -R darekkasan/qwen4
gh run watch -R darekkasan/qwen4
```

Or pass a different target: `gh workflow run "Push to Replicate" -R darekkasan/qwen4 -f model_name=you/other`.

## Run it

```bash
replicate run darekkasan/qwen4 -i prompt="hello"
```

Cold boot downloads ~60GB of FP8 weights from HF; keep the model warm.

## Optional overrides

- `QWEN4_MODEL` — HF repo to load (default `Qwen/Qwen4-35B-A3B-FP8`; BF16 needs >80GB).
- `VLLM_ARGS` — extra `vllm serve` flags, e.g. on Blackwell
  `--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8`.
