#!/usr/bin/env bash
set -euo pipefail
base=/opt/qwen4/work/fp4-pv-prefill-sglang
probe=/opt/qwen4/work/infrarig-qsa-ab
test ! -e "$probe"
git -C "$base" diff --binary > /opt/qwen4/work/infrarig-qsa-baseline.patch
sha256sum /opt/qwen4/work/infrarig-qsa-baseline.patch
git -C "$base" worktree add --detach "$probe" 8f304aa56a51ce6bedacc4461ce5a2f2082794c3
git -C "$probe" apply /opt/qwen4/work/infrarig-qsa-baseline.patch
python3 - <<'PY'
from pathlib import Path
p = Path("/opt/qwen4/work/infrarig-qsa-ab/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py")
s = p.read_text()
old = """        sequence_lens_tensor = torch.tensor(
            sequence_lens, dtype=torch.int32, device=q.device
        )"""
new = """        sequence_lens_tensor = forward_batch.seq_lens.to(
            device=q.device, dtype=torch.int32
        )"""
assert s.count(old) == 1
p.write_text(s.replace(old, new))
PY
git -C "$probe" diff --stat
