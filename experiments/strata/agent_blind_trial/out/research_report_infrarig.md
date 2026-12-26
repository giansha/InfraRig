# InfraRig Research Review Report

## 1. Summary & Review Gates

- **Schema:** `1`  **Study Kind:** `migration`  **Baseline:** `st_s176_c1024_nospec`
- **Study Digest:** `7be21ce45f612b5e073520eb13f91d91c9f80f124788bf87c309a028bd52304c`
- **Checklist Passed:** `True`

| Gate | Status | Passed | Summary |
| --- | --- | --- | --- |
| `workload_parity` | `passed` | `True` | All compared variants share identical input arrival sequences. |
| `resource_integrity` | `passed` | `True` | No duplicated shared resources detected in structural diffs. |
| `feasibility_resolved` | `passed` | `True` | No unresolved unknown-feasibility candidates threaten the Pareto frontier. |
| `migration_negative_transfer` | `not_applicable` | `None` | No migration audit attached. |
| `hypothesis_convergence` | `not_applicable` | `None` | No competing hypothesis evaluation or probe plan attached. |
| `simpy_parity` | `passed` | `True` | SimPy parity status: passed. |

## 2. Multi-Metric Trade-Offs & Shortlist

| Objective | Direction | Unit | Boundary | Tie Band |
| --- | --- | --- | --- | --- |
| `total_ms` | lower | ms | end_to_end | 0.03 |
| `tpot_ms` | lower | ms/tok | decode | 0.03 |
| `prompt_ms` | lower | ms | prefill | 0.03 |

| Constraint | Op | Limit | Unit | Hard |
| --- | --- | --- | --- | --- |
| `predicted_vram_mib` | `<=` | `30991` | MiB | True |

- **Consensus (K=1):** `st_s176_c2048_nospec`
- **Shortlist (K=2, solver=`exact_enum`):** `st_s128_c1024_nospec, st_s176_c2048_nospec`
- **Worst-case Regret:** `0`
- **Unanimous Exclusions:** st_s128_c1024_nospec (dominated), st_s160_c1024_spec3 (dominated), st_s176_c1024_nospec (dominated), st_s176_c256_nospec (dominated), st_s256_c1024_nospec (infeasible), st_s64_c1024_nospec (dominated)

| Scenario | Front | Epsilon Band | Dominated | Unresolved | Infeasible |
| --- | --- | --- | --- | --- | --- |
| `optimistic` | `st_s176_c2048_nospec` | `-` | `st_s128_c1024_nospec, st_s160_c1024_spec3, st_s176_c1024_nospec, st_s176_c256_nospec, st_s64_c1024_nospec` | `-` | `st_s256_c1024_nospec` |
| `nominal` | `st_s176_c2048_nospec` | `-` | `st_s128_c1024_nospec, st_s160_c1024_spec3, st_s176_c1024_nospec, st_s176_c256_nospec, st_s64_c1024_nospec` | `-` | `st_s256_c1024_nospec` |
| `pessimistic` | `st_s176_c2048_nospec` | `-` | `st_s128_c1024_nospec, st_s160_c1024_spec3, st_s176_c1024_nospec, st_s176_c256_nospec, st_s64_c1024_nospec` | `-` | `st_s256_c1024_nospec` |

## 3. Structural Diff & Risk Checks

| Variant | Identical | Comp +/-/~ | Res +/-/~ | Links +/- | Flags (H/M/L) |
| --- | --- | --- | --- | --- | --- |
| `st_s128_c1024_nospec` | `False` | 0/0/2 | 0/0/0 | 0/0 | 0/0/0 |
| `st_s160_c1024_spec3` | `False` | 8/0/4 | 0/0/0 | 11/0 | 0/0/0 |
| `st_s176_c2048_nospec` | `False` | 0/0/2 | 0/0/0 | 0/0 | 0/0/0 |
| `st_s176_c256_nospec` | `False` | 0/0/2 | 0/0/0 | 0/0 | 0/0/0 |
| `st_s256_c1024_nospec` | `False` | 0/0/2 | 0/0/0 | 0/0 | 0/0/0 |
| `st_s64_c1024_nospec` | `False` | 0/0/2 | 0/0/0 | 0/0 | 0/0/0 |

## 4. Migration Coverage & Negative-Transfer Audit

_Not applicable_

## 5. Competing Hypotheses & Probe Plan

_None_

## 6. Reversal Boundaries & Bottleneck Shifts

_None_

## 7. Reproducibility Manifest & Cost Accounting

- **study_digest:** `7be21ce45f612b5e073520eb13f91d91c9f80f124788bf87c309a028bd52304c`
- **sha256[st_s128_c1024_nospec@nominal]:** `6993a45ef989150804d539724067d6cec6041e6157ece403e919e703ed93c32c`
- **sha256[st_s128_c1024_nospec@optimistic]:** `18d28472b97bf925822461a42a718202ef2187f3070af1f7b715d734098bbb01`
- **sha256[st_s128_c1024_nospec@pessimistic]:** `4761136b3fcdae8a3ec80ec96138c7ad7c7a7686744cdc144b1223f083a071ca`
- **sha256[st_s160_c1024_spec3@nominal]:** `904d5d48fd1e5d9ae8218024862ab665cff1da0b6239dc1accf98477354e296b`
- **sha256[st_s160_c1024_spec3@optimistic]:** `41e3a94337a64f6990fa12a89943057b99000964197e815ba83a2b67cb889e82`
- **sha256[st_s160_c1024_spec3@pessimistic]:** `b93d5a3f213913079ec1262ba1bed04ea64274a901d559bb27f225a6588f4539`
- **sha256[st_s176_c1024_nospec@nominal]:** `c5fcd30f58a844a78b2805eaa154674325e7bd5a819bc60a00f5e1e051dc612c`
- **sha256[st_s176_c1024_nospec@optimistic]:** `55d2202e40bcecfe275838a34a47a2835792f92028c80df2010d00a00310d818`
- **sha256[st_s176_c1024_nospec@pessimistic]:** `afe73d7f3aa98c0edd59cb7171a656a8351941101d0c2c88397130335f02469a`
- **sha256[st_s176_c2048_nospec@nominal]:** `967d6abc2abd30827a692bc88fcf6f2917a72b1f15ac632d22d9b6d51eb9701f`
- **sha256[st_s176_c2048_nospec@optimistic]:** `866d98bd3ccdfd76c167fd8f04eefb7c1c3a91dee1132899a08e4d5bd79467dc`
- **sha256[st_s176_c2048_nospec@pessimistic]:** `dd18872486c5d60295c44ab80e58f318fe6ce0cbb6d60f11de6e5f021c68e602`
- **sha256[st_s176_c256_nospec@nominal]:** `42ef35bbfaf790fec09b87b45766d9fccf59fdd7df5ee47590c9f42b5e0537a0`
- **sha256[st_s176_c256_nospec@optimistic]:** `560e039ce461ed0e81a1079e8b7d676b1f13079ea7f46bc17d4c19a410343276`
- **sha256[st_s176_c256_nospec@pessimistic]:** `5b3362962f39a7d03fed21dc58a2c7f66f115b0ecfee473f44f96c08a2865446`
- **sha256[st_s256_c1024_nospec@nominal]:** `c0e6ffc28858521407b143ee7d74a6eb6b1c0d08876304b89de5897a7cd70062`
- **sha256[st_s256_c1024_nospec@optimistic]:** `10c34943b26eea0ea55f5b8f26fbbc61e112f0e46e6815f8891230e066005bba`
- **sha256[st_s256_c1024_nospec@pessimistic]:** `bd208b52d1cbfac2b386130fdf3c414873e8c06cbc05471ab18401cbb1740a3a`
- **sha256[st_s64_c1024_nospec@nominal]:** `38b4fcb120a2cb6d088851a89a78f3de7aec913abd614473c546f36248804535`
- **sha256[st_s64_c1024_nospec@optimistic]:** `32ec174990ca7351636deef2540239e857f9fed573b483d048b5f449259df6fc`
- **sha256[st_s64_c1024_nospec@pessimistic]:** `eb74f6070dcb9a363f2da1cb085341b8c90f81806e78e1afe80bc0d252d53ee7`
- **simpy_parity:** `passed` (checked=4)
- **cost[cache_hits]:** `0`
- **cost[exact_runs]:** `21`
- **cost[exact_wall_s]:** `2.0529`
- **cost[scenarios_count]:** `3`
- **cost[simpy_parity_status]:** `passed`
- **cost[total_pairs]:** `21`
- **cost[total_wall_s]:** `2.5773`
- **cost[unique_models]:** `21`
- **cost[variants_count]:** `7`
