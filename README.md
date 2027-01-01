# FPGA telemetry anomaly detector

[![CI](https://github.com/jiscop85/fpga-telemetry-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/jiscop85/fpga-telemetry-anomaly/actions/workflows/ci.yml)

A streaming anomaly detector for satellite telemetry written in Verilog: integer
features computed one sample per clock, then boosted decision trees walked from
block RAM. Hardware follow-up of
[satellite-telemetry-anomaly](https://github.com/jiscop85/satellite-telemetry-anomaly),
on the same ESA OPS-SAT benchmark
([OPSSAT-AD](https://zenodo.org/records/15108715), CC BY 4.0).

```
samples -> running statistics (1 per clock) -> 24 log-domain features
        -> 64 trees of depth 4 -> score, anomaly flag
```

- No divider and no multiplier: ratios are differences of an 8*log2 approximation.
- The Python reference model and the RTL agree **bit for bit** on all
  2123 segments (0 mismatches in features or score).

## Measured results

| | |
|---|---|
| Test F1 / precision / recall | 0.955 / 0.972 / 0.938 |
| Test AUC-PR | 0.989 |
| Decision latency after the last sample | 643 clocks (constant) |
| Max clock, place-and-route estimate | 61.5 MHz |
| Latency at that clock | 10.45 us |
| Logic / flip-flops / block RAM / multipliers | 3120 / 707 / 2 / 0 |

Target used for the estimate: Lattice ECP5-25, open flow (Yosys, nextpnr).
The float software detector in the companion project reaches F1 0.964, and the
benchmark paper's best is 0.946 (not re-run here). Numbers are in
[results/report.json](results/report.json).

## Reproduce

Needs Python 3.10+ and [Icarus Verilog](https://bleyer.org/icarus/).

```bash
pip install -e ".[synth]"
python -m fpga_anomaly
```

`python -m fpga_anomaly --no-synth` skips place and route. Tests: `pytest`.

## Limitations

- **Not run on a physical FPGA.** Behaviour comes from simulation; timing and
  resources are tool estimates without pin constraints.
- One segment is processed at a time: input stalls for 643 clocks after each.
- Segments must be cut beforehand, and inputs scaled to 24-bit integers with a
  per-channel factor taken from the training data.
- Tree size was chosen by cross-validation on training data; the benchmark split
  is random, so results on later data are likely lower.

## Licence

Code: MIT.
