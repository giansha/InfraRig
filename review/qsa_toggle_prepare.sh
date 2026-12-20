#!/usr/bin/env bash
set -euo pipefail
src=/opt/qwen4/work/infrarig-qsa-ab/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py
backup=/opt/qwen4/work/infrarig-qsa-candidate-v1.py
test ! -e "$backup"
cp "$src" "$backup"
cp /mnt/c/Users/sshadmin/AppData/Local/Temp/infrarig-qsa-toggle.py /opt/qwen4/work/infrarig-nvtx/qsa_toggle_probe.py
python3 - <<'PY'
from pathlib import Path
p = Path("/opt/qwen4/work/infrarig-qsa-ab/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py")
s = p.read_text()
old = """        sequence_lens_tensor = forward_batch.seq_lens.to(
            device=q.device, dtype=torch.int32
        )"""
new = """        from qsa_toggle_probe import sequence_lengths

        sequence_lens_tensor = sequence_lengths(sequence_lens, forward_batch, q.device)"""
assert s.count(old) == 1
p.write_text(s.replace(old, new))
PY
sha256sum "$backup" "$src" /opt/qwen4/work/infrarig-nvtx/qsa_toggle_probe.py
