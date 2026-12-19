# T6 pre-registration · before T4 development

The repository's Qwen and Strata slices, previously reported 5090 D runs,
T0–T3, G1–G5, example EP workloads and any upstream preset measurements are
development evidence. A search of the repository experiments, reviews and
cookbook docs found no timings for the following local kernel. It will be
authored for this evaluation. Do not time it until predictions and scoring
rules are committed. Static compilation and device property queries are allowed.

- V2 unseen loads with a new FP32 CUDA grouped GEMM on the local RTX 4070
  Laptop GPU. No claim of framework, tensor-core or serving transfer.
- Four distinct expert matrices, N=128, K=256. Two routed row vectors
  (79,77,73,71) and (263,19,11,7). One assignment per row, contiguous layout.
- Compare M tiles 4, 8, 16 with N and K tiles 16, one CTA per output tile.
  Execute padded tails with zero fills, valid output only. Shared-memory
  staging, FP32 FMA, single launch, no host preparation in the timed region.
- Keep both loads out of development and correctness fixtures. Freeze the
  detailed protocol, predictions and source hashes separately. No result
  from these loads may drive a revision scored against the same holdout.
