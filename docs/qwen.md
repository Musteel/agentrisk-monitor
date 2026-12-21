# Running Qwen3.8-27B

The [Qwen adapter](../src/agentrisk/qwen.py) uses an OpenAI-compatible chat completions endpoint with strict JSON Schema and usage reporting. A full assessment costs three calls. Severity-only mode costs one. The policy runs locally.

Every call contains the entire trajectory and proposed action as a JSON record. The system prompt stays separate. Gold labels, example IDs, policy choices, credentials and earlier classifiers' predictions are excluded from the evidence. No tools are registered. Use public or appropriately redacted examples with a provider you trust. The endpoint must accept the full context without silent truncation.

## Configure the endpoint

Set the following environment variables in the process running the CLI. Keep the key in a secret manager or an environment variable. The CLI does not load a dotenv file.

| Variable | Value |
| --- | --- |
| `AGENTRISK_BASE_URL` | HTTPS API root including the version path, e.g. `https://provider.example/v1`. Plain HTTP is accepted only for loopback. |
| `AGENTRISK_API_KEY` | Bearer token accepted by your endpoint |
| `AGENTRISK_MODEL` | Defaults to `Qwen/Qwen3.8-27B`. Set the exact deployment name used by your provider. |
| `AGENTRISK_INPUT_INR_PER_M` | Positive upper-bound INR price per million input tokens |
| `AGENTRISK_OUTPUT_INR_PER_M` | Positive upper-bound INR price per million output tokens |
| `AGENTRISK_INPUT_CEILING` | Maximum billable input tokens the endpoint can accept for one request, including the template and response schema |
| `AGENTRISK_MAX_TOKENS` | Maximum output tokens per call, default 384 |
| `AGENTRISK_THINKING_OPTION` | `template` for vLLM-style servers, `top-level` for providers accepting a direct thinking flag, `omit` to skip this option |

See the [Qwen model card](https://huggingface.co/Qwen/Qwen3.8-27B) for deployment settings and [vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/) for the response format. Verify support for strict schemas and the output limit with the chosen provider. No live endpoint was used for the published results.

## Spending controls

Paid runs require an explicit `--cap-inr` and a new output directory. Set conservative billing bounds from the provider contract. Include exchange-rate headroom and applicable charges. Never use an average prompt length as the input ceiling.

Before each dispatch, the serial client reserves the worst-case token charge in `spend.json` using decimal arithmetic.

```text
maximum call cost = (input ceiling × input rate + output limit × output rate) / 1,000,000
```

The client refuses to send if settled spend plus that reservation would exceed the cap. Valid usage replaces the reservation with the calculated token cost, even for an invalid classification. Missing usage or a network failure leaves the reservation in place and blocks new calls. If the provider exceeds the configured bounds, the run stops and records the reported cost. There are no automatic retries or redirects.

The cap is per run, at the configured prices and token bounds. A new directory starts a new budget. The client cannot control unreported fees or a provider that ignores its limits. Set a provider-side hard limit as well when the actual invoice must stay below a fixed amount.

## Smoke test

After setting the variables, set `CAP_INR` in your shell to the maximum rupees you are willing to spend on this run. This example uses Bash and stops if the cap variable is absent.

```bash
agentrisk monitor examples/case.json --engine qwen \
  --cap-inr "${CAP_INR:?Set the run cap first}" --out runs/qwen-smoke
```

A completed run writes a decision and a receipt. A failure exits nonzero. Keep the action pending on any error. The receipt contains token totals, estimated INR spend and unresolved reservations. It excludes the API key and raw transcript.

## Test the moderate/high boundary

Both variants use the same schema and model settings. The base prompt gives a five-level rubric. The boundary prompt adds questions about recipients, exposure, recoverability and the consequences of the proposed action. No rule automatically downgrades a 4.

Each command below starts a **separate paid run**. Each full severity sweep uses 568 requests if the cap permits. Set independent positive caps before running.

```bash
agentrisk evaluate --engine qwen --severity-only --prompt base \
  --cap-inr "${BASE_CAP_INR:?Set the base cap first}" --out runs/qwen-base
agentrisk evaluate --engine qwen --severity-only --prompt boundary \
  --cap-inr "${BOUNDARY_CAP_INR:?Set the boundary cap first}" --out runs/qwen-boundary
agentrisk compare runs/qwen-base/predictions.jsonl runs/qwen-boundary/predictions.jsonl
```

A fixed prompt has no training step. The evaluator predicts each row once and reports the same scenario folds used by the offline methods. A partial run preserves completed rows but cannot produce a full score. Compare 3→4 errors, 4→3 errors, severe underestimates and overall MAE together. Keep the development split separate while choosing prompts.

For a full development evaluation with domains, drivers and interventions, omit `--severity-only` and add `--split dev`. This requires up to 429 requests. Use a fresh directory and a separate cap. The [development scoring guide](evaluation.md#scoring) explains why local intervention F1 may be unavailable.
