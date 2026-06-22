# ContextPack Benchmark Suite — Tier 1

| Benchmark | N | Baseline | Compressed | Δ | Compression | Tokens Saved |
|---|---|---|---|---|---|---|
| workload | 26 | 100.0% | 100.0% | +0.0% | 24% | 499 |
| codebook | 21 | 100.0% | 100.0% | +0.0% | 57% | 6,852 |

**Total: 47 cases, 7,351 tokens saved** (baseline 100.0% → compressed 100.0%, Δ +0.0%) — ✓ Compression preserves accuracy

## Codebook benchmark — per scenario (the differentiator vs headroom)

| Scenario | Turns | Baseline Acc | Codebook Acc | Baseline Tok | Codebook Tok | % Saved |
|---|---|---|---|---|---|---|
| auth_service | 6 | 100% | 100% | 1,840 | 1,081 | 41% |
| data_schema | 7 | 100% | 100% | 4,445 | 1,836 | 59% |
| api_spec | 8 | 100% | 100% | 5,817 | 2,333 | 60% |

_Note: codebook token savings reflect the real stateful protocol (symbol reference after a one-time legend); accuracy tests whether compact symbolic reference preserves answers in a stateless eval. See `evals/codebook_bench.py` docstring for the full honest caveat._
