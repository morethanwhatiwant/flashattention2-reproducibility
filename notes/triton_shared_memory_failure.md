# Triton Shared-Memory Failure on A6000

Finding:
Triton failed on hdim=128 due to SM86 shared-memory capacity.

Evidence:
- Required shared memory: 163,842 B
- A6000 SM86 limit: 101,376 B
- A100 SM80 limit: ~164 KB

Interpretation:
This is a per-block shared-memory capacity issue, not total VRAM OOM.
Reducing batch size does not fix it.
This is a baseline portability limitation, not an FA2 correctness issue.

Original evidence excerpt:
- `results_raw/a6000/triton_failure/triton_shmem_oom_error_excerpt.txt`
- `tables/a6000/triton_shmem_oom_error_excerpt.txt`
