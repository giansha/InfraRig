set -eu
python3 - <<'PY'
from pathlib import Path
import os
import secrets
p = Path("/opt/qwen4/work/infrarig-serving-profile.sh")
s = Path("/opt/qwen4/run_qwen4.sh").read_text()
for marker in (
    "/opt/qwen4/work/qsa-prefill-indexer-sglang/python",
    "/opt/qwen4/sglang.log",
    '--host "0.0.0.0"',
    '--port "10061"',
    "  --tp-size 1",
):
    if s.count(marker) != 1:
        raise RuntimeError("unexpected starting script marker: " + marker)
key = secrets.token_hex(24)
keyfile = Path("/opt/qwen4/work/infrarig-profile-key")
keyfile.write_text(key)
keyfile.chmod(0o600)
s = s.replace("/opt/qwen4/work/qsa-prefill-indexer-sglang/python", "/opt/qwen4/work/fp4-pv-prefill-sglang/python")
if os.environ.get("INFRARIG_QSA_CANDIDATE") == "1":
    s = s.replace("/opt/qwen4/work/fp4-pv-prefill-sglang/python", "/opt/qwen4/work/infrarig-qsa-ab/python")
if os.environ.get("INFRARIG_NVTX") == "1":
    s = s.replace('export PYTHONPATH="', 'export PYTHONPATH="/opt/qwen4/work/infrarig-nvtx:')
    s = s.replace('export PYTHONUNBUFFERED=1', 'export PYTHONUNBUFFERED=1\nexport SGLANG_ENABLE_NVTX_SCHEDULER=1')
log = "infrarig-qsa-candidate.log" if os.environ.get("INFRARIG_QSA_CANDIDATE") == "1" else "infrarig-serving-profile.log"
s = s.replace("/opt/qwen4/sglang.log", "/opt/qwen4/work/" + log)
s = s.replace('--host "0.0.0.0"', '--host "127.0.0.1"')
s = s.replace('--port "10061"', '--port "10072"')
s = s.replace('  --tp-size 1', f'  --admin-api-key "{key}"\n  --tp-size 1')
p.touch(mode=0o600, exist_ok=True)
p.chmod(0o600)
p.write_text(s)
PY
if [ "${INFRARIG_NSYS:-0}" = 1 ]; then
    tag=infrarig-prefill-nvtx
    if [ "${INFRARIG_QSA_CANDIDATE:-0}" = 1 ]; then tag=infrarig-qsa-candidate; fi
    if [ "${INFRARIG_QSA_TOGGLE:-0}" = 1 ]; then tag=infrarig-qsa-toggle; fi
    exec /opt/qwen4/work/infrarig-nsys/target-linux-x64/nsys profile --session-new="$tag" --start-later=true --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-graph-trace=node --output="/opt/qwen4/work/$tag" --force-overwrite=true bash /opt/qwen4/work/infrarig-serving-profile.sh
fi
exec bash /opt/qwen4/work/infrarig-serving-profile.sh
