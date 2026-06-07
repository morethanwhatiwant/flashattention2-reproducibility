# FA1 A6000 Metric Availability

FA1 on A6000 was measured separately using FA1 v1.0.9.

Metric availability:
- Forward only: hdim64 available, hdim128 available
- Backward only: hdim64 available, hdim128 hardware guard
- Forward + backward: hdim64 available, hdim128 blocked by backward-side guard

Interpretation:
FA1 on A6000 is a metric-level baseline, not a single all-or-nothing backend.
Missing hdim128 backward/fwd+bwd bars must be reported as unavailable, not silently dropped.

Original evidence excerpt:
- `results_raw/a6000/fa1_metric_availability/fa1_hardware_guard_error_excerpt.txt`
- `tables/a6000/fa1_hardware_guard_error_excerpt.txt`
