"""How many cores a CPU-bound job may take, and why it is not all of them.

This machine boots with ``threadirqs rcu_nocbs=all`` (and ``preempt=full``),
which makes interrupt handlers and RCU callbacks ordinary schedulable threads
rather than privileged contexts. A job that occupies every core therefore
starves the kernel's own threads: RCU grace periods stop completing, the input
stack misses timers by seconds, and the box hard-locks. There is **no OOM
message** when this happens -- the journal simply stops mid-line -- so it reads
like a power failure rather than a resource exhaustion.

Observed 2026-09-13: LightGBM at its own default (``n_jobs=-1``, every core)
took the machine down roughly seven minutes in, with 22 GB of RAM still free.

Leaving a few cores genuinely idle is what prevents it. Trimming 32 workers to
30 does not, because 30 busy cores starve the kthreads much as 32 do -- the
reservation has to be big enough that there is always somewhere for them to run.
Running the job under ``nice -n 15`` is the complementary half, and the two are
worth combining for anything long. See AGENTS.md, "Before training or inference".
"""
from __future__ import annotations

import os

#: Cores left free for the kernel's IRQ and RCU threads.
RESERVED_CORES: int = 4


def default_worker_threads(reserved: int = RESERVED_CORES) -> int:
    """Worker count for a CPU-bound job, leaving ``reserved`` cores for the kernel."""
    return max(1, (os.cpu_count() or 1) - reserved)
