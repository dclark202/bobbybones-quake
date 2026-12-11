"""Shared runtime utilities (runtime/fast_dist.py: FastCat; runtime/shm_pool.py: the workers' shared memory), imported by their modules'
own names. This file imports nothing: a trainer's worker imports runtime.shm_pool alone, and pulling torch in through here cost every
worker process 0.67 GB of committed memory (30 workers: 20 GB; the full-size run of 12-08 ran out of virtual memory)."""
