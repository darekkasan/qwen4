# qwen4 on Replicate

Qwen4-35B-A3B (FP8) served by vLLM, packaged with Cog, built in GitHub Actions.
Scaffolded with `cog init`, patched: `cog.yaml` (GPU/CUDA/python + managed weights),
`requirements.txt` (vllm), `run.py` (vllm server + streaming proxy), workflows (dead
`setup-cog` action replaced with pinned binary install).

## How weights work

`cog.yaml` declares the HF checkpoint as **managed weights** (`weights:` + `model:`).
`cog weights import` (in CI) downloads from HF once, pushes 60GB of OCI layers to
r8.im; `weights.lock` is cached as a workflow artifact so later imports skip the
download. `cog push` publishes the image + weights bundle; Replicate mounts weights
at `/src/weights` at boot — no HF download on cold boot.

## One-time setup

1. Create the model page first — `cog push` does not create it: https://replicate.com/create
   - owner **socchan-proxy-2**, name **qwen4-35b-a3b-fp8**, private is fine.
   - The CLI/API token secrets must belong to (or have write access to) that account.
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

First run: downloads 60GB in the runner (slow). Later runs: weights.lock matches → skipped.

Or pass a different target: `gh workflow run "Push to Replicate" -R darekkasan/qwen4 -f model_name=you/other`.

## Safe push (test predictions before publish)

```bash
gh workflow run cog-safe-push -R darekkasan/qwen4 -f model=socchan-proxy-2/qwen4-35b-a3b-fp8
```

Runs one fixed-input test prediction against `socchan-proxy-2/qwen4-35b-a3b-fp8-test`, then pushes.
No Anthropic key needed (fuzzing off in `cog-safe-push.yaml`). Needs `REPLICATE_API_TOKEN`
and `COG_TOKEN` secrets (the CLI token value is the same as `REPLICATE_CLI_AUTH_TOKEN`).

## Run it

```bash
replicate run socchan-proxy-2/qwen4-35b-a3b-fp8 -i prompt="hello"
```

## Optional overrides

- `QWEN4_MODEL` — weights source override (default `/src/weights`, mounted from the bundle;
  set a HF repo id to fall back to downloading).
- `VLLM_ARGS` — extra `vllm serve` flags, e.g. on Blackwell
  `--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8`.
