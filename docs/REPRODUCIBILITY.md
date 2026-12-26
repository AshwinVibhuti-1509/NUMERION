# NUMERION Reproducibility

All benchmarks use fixed seeds (`20261224`), `time.perf_counter_ns()`, untimed warm-ups, GC disabled during timing, and archived environment metadata.
Mutation campaigns record `runner_sha256`, `inventory_sha256`, original/mutated file SHA-256, compile status, and assertion-failure classification.
