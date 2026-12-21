#!/bin/bash
set -eu
umask 077
dir=/opt/qwen4/work/infrarig-p0-2a
mkdir -p "$dir"
export INFRARIG_P0_BUDGET="${1:-4096}"
python3 - <<'PY'
from pathlib import Path
import os
import secrets
p = Path('/opt/qwen4/work/infrarig-p0-2a')
budget = os.environ['INFRARIG_P0_BUDGET']
if budget not in ('4096', '8192'):
    raise ValueError(budget)
source = Path('/opt/qwen4/run_qwen4.sh').read_text()
replacements = [
    ('/opt/qwen4/work/qsa-prefill-indexer-sglang/python',
     '/opt/qwen4/work/fp4-pv-prefill-sglang/python', 1),
    ('/opt/qwen4/sglang.log', str(p / f'service-{budget}.log'), 2),
    ('--host "0.0.0.0"', '--host "127.0.0.1"', 1),
    ('--port "10061"', '--port "10073"', 1),
    ('--chunked-prefill-size "2048"', f'--chunked-prefill-size "{budget}"', 1),
]
for old, new, count in replacements:
    if source.count(old) != count:
        raise RuntimeError(f'unexpected launch marker: {old}')
    source = source.replace(old, new)
if os.environ.get('INFRARIG_P0_PROFILE') == '1':
    marker = '  --tp-size 1'
    if source.count(marker) != 1:
        raise RuntimeError(f'unexpected launch marker: {marker}')
    key = secrets.token_hex(24)
    keyfile = p / 'admin-key'
    keyfile.touch(mode=0o600)
    keyfile.chmod(0o600)
    keyfile.write_text(key)
    source = source.replace(marker, f'  --admin-api-key "{key}"\n{marker}')
launcher = p / 'service.sh'
launcher.touch(mode=0o600)
launcher.chmod(0o600)
launcher.write_text(source)
PY
exec bash "$dir/service.sh"
