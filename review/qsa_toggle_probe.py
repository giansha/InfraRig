"""Toggle two QSA length-tensor paths in the isolated diagnostic process.

This module is injected only into the research worktree. The scheduler receives
SIGUSR1 between requests and records the new mode in a private file. Both
paths emit equivalent NVTX scopes. It is not a production implementation.
"""
import signal
import os
from pathlib import Path

import torch

MODE_FILE = Path("/opt/qwen4/work/infrarig-qsa-toggle-mode")
_candidate = False


def _switch(_signum, _frame):
    global _candidate
    _candidate = not _candidate
    MODE_FILE.write_text(f"{os.getpid()} {'candidate' if _candidate else 'baseline'}")


signal.signal(signal.SIGUSR1, _switch)
MODE_FILE.write_text(f"{os.getpid()} baseline")


def sequence_lengths(cpu_lengths, batch, device):
    name = "infrarig.qsa.candidate" if _candidate else "infrarig.qsa.baseline"
    with torch.cuda.nvtx.range(name):
        if _candidate:
            return batch.seq_lens.to(device=device, dtype=torch.int32)
        return torch.tensor(cpu_lengths, dtype=torch.int32, device=device)
