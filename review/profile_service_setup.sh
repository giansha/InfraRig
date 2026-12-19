set -eu
python3 - <<'PY'
from pathlib import Path
import secrets
key = secrets.token_hex(24)
keyfile = Path("/opt/qwen4/work/infrarig-profile-key")
keyfile.write_text(key)
keyfile.chmod(0o600)
p = Path("/opt/qwen4/work/infrarig-serving-profile.sh")
s = Path("/opt/qwen4/run_qwen4.sh").read_text()
s = s.replace("/opt/qwen4/work/qsa-prefill-indexer-sglang/python", "/opt/qwen4/work/fp4-pv-prefill-sglang/python")
s = s.replace("/opt/qwen4/sglang.log", "/opt/qwen4/work/infrarig-serving-profile.log")
s = s.replace('--host "0.0.0.0"', '--host "127.0.0.1"')
s = s.replace('--port "10061"', '--port "10072"')
s = s.replace('  --tp-size 1', f'  --admin-api-key "{key}"\n  --tp-size 1')
p.write_text(s)
PY
exec bash /opt/qwen4/work/infrarig-serving-profile.sh
