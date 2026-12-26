# P0 serving acquisition, 2026-12-21 local time

The pinned `campus-target` SSH configuration accepted batch authentication.
Initially Ubuntu-Qwen4 was stopped and the NVIDIA RTX 5090 D reported 0 MiB
used and 0% utilization. Read-only inspection initially restored the stopped
state. Subsequent isolated serving and profiling used 4096 and 8192 chunks.
Afterward the isolated service and telemetry were stopped, its temporary key
and generated launcher removed, and Ubuntu-Qwen4 returned to stopped. The GPU
reported 0 MiB and 0% utilization.

The existing `/opt/qwen4/run_qwen4.sh` sets chunked prefill to 2048 and max
running requests to 2, FP4 KV, FP16 PV, DFLASH, HiCache and disabled prefill
CUDA graphs. The script uses a different Python source path from the prior
diagnostic, which explicitly substituted `fp4-pv-prefill-sglang` and an
isolated loopback endpoint. The system script and source were not modified.
The earlier diagnostic documented SGLang HEAD `8f304aa56a51ce6bedacc4461ce5a2f2082794c3`
and dirty diff SHA-256 `52e43073245dec46bf76698f9628b476db275c31947bf7c48639ff33f578298e`;
those fingerprints were not independently rechecked in this run and must not
be treated as verified-current. The InfraRig checkout started at `d829e68`.

In the prior diagnostic source's `scheduler.py` around lines 4739–4772,
the chunk limit and `max_prefill_tokens` are distinct inputs to the prefill
adder; a policy token budget can constrain both, while mixed decode rows and
dynamic chunk sizing affect the effective values. Thus a command-line chunk
size alone cannot establish equivalence with the simulation's total token
budget. Capture actual batch composition and explain any mismatch before
comparing timings. This inspection does not establish which constraints will
activate for the proposed workloads.

Block 3 ran 4096 then 8192 (five burst pairs and four long pairs); block 4
ran 8192 then 4096 (five burst pairs). In block 4, 8192 followed long requests
while 4096 followed a fresh service start; this is not a fully balanced
warmup history. The first abandoned block was contaminated by a still-running
client and is excluded. Each condition used a separate, warmed loopback
service, and the logs and raw traces are retained under `dist/` and on the
target in the isolated work directory.

One additional instrumented burst per budget was captured after a fresh
startup and separate warmup using the ephemeral admin-key endpoint. The
existing `review/profile_trace_summary.py` found 11/7 prefill ranges for
4096/8192. Of the matched GPU correlations 0/90864 and 12443/87634,
respectively, ended before the associated host call began. A separate
same-process check including runtime and driver correlations found 0/103229
and 15181/96019 impossible orderings. The latter trace cannot establish
CPU-to-GPU timing; neither capture isolates exposed host
overhead. Median instrumented prefill scopes were 164.895/465.687 ms and
include device execution and waits. They are not uninstrumented latency or
CPU-only costs. One-second GPU telemetry had long sampling gaps, so it does
not establish frequency during the measurement windows.

Raw sample files are `dist/p0-{4096,8192}-block3.jsonl` and
`dist/p0-{4096,8192}-block4.jsonl`. Scheduler log extracts are
`dist/p0-4096-first-prefill.log`, `dist/p0-8192-prefill.log`, and
`dist/p0-4096-prefill.log`; only the first contains an earlier contaminated
attempt, distinguishable by scheduler PID. The new trace files are
`dist/p0-trace{4096,8192}.gz`, summarized by
`python review/profile_trace_summary.py dist/p0-trace4096.gz` and the analogous
8192 command. One-second polling files are `dist/p0-gpu-{4096,8192}.csv`.
The launcher takes 4096 or 8192 as its first argument. Enable the isolated
profile endpoint with `INFRARIG_P0_PROFILE=1` for the separate annotated run.
Replay the guarded CPU/GPU check with
`python -m review.p0_trace_windows dist/p0-trace4096.gz dist/p0-trace8192.gz`.
When including runtime and driver events, all kernels have a matching call.
The ordering check flags 0/103229 at 4096 and 15181/96019 at 8192, so the
summary suppresses CPU/GPU overlap fields for 8192.
Trace capture used synthetic prompts and `with_stack=False`,
`record_shapes=False`; the 4096 and 8192 trace sessions are separate from
the timing blocks and each other.

There is no basis for comparing the 8.15/11.07 ms simulation thresholds to the
live host. Existing previous-run evidence is in
`docs/research/zh/PREFILL_CTA_DIAGNOSIS.md` and should not be presented as this test.
