# grid-outage-screener

[![CI](https://github.com/SlateGitOrg/grid-outage-screener/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/grid-outage-screener/actions/workflows/ci.yml)

![grid-outage-screener](assets/hero.png)

N-1 contingency screening with a message-passing graph neural network trained on AC power flow. The network predicts the post-outage loading of every line, and a threshold fixed on validation data decides which outages still need an exact AC solve. It is tuned for zero missed overloads on outages it never saw in training, and it catches the reactive overloads that a linear DC screen misses. All data is synthetic and generated from a seed.

## The problem

Transmission operators re-run N-1 contingency analysis, which checks every single-line outage, every few minutes as load and generation shift. On a large system that means thousands of AC power-flow solves per cycle. Linear DC screens are fast but miss overloads driven by reactive flow and voltage drop. An ML surrogate that misses even one overload is worse than none. The question is not mean error but whether a screen can miss no overloads and still skip most of the exact solves.

## How it works

```mermaid
flowchart TD
    G["Seeded 24-bus grid<br/>3 areas, 36 lines"] --> OP["Operating points<br/>80 train / 20 val / 30 test"]
    OP --> AC["AC Newton-Raphson<br/>for every N-1 outage"]
    OP --> DC["DC power flow<br/>PTDF and LODF screen"]
    AC --> DS["Scenarios<br/>post-outage line loading"]
    DC --> DS
    DS --> TR["GNN trains on<br/>seen outages only"]
    TR --> VAL["Validation set fixes the threshold<br/>flags every validation overload, minus margin"]
    VAL --> S1["Stage one: GNN scores each contingency"]
    S1 -->|"max predicted loading above threshold"| S2["Stage two: exact AC solve"]
    S1 -->|"below threshold"| SKIP["Skipped"]
    S2 --> REP["Report: recall, misses, AC solves avoided, seconds"]
    SKIP --> REP
```

- `grid`: 24 buses in 3 areas and 36 lines (meshed rings, inter-area ties, two radial spurs), per-unit impedances with X/R of 5-10, line charging, thermal ratings, 5 PV buses and a slack bus. One weakly supported area has power factor 0.85 loads on long lines.
- `acpf`: Newton-Raphson AC power flow in polar form with an analytic Jacobian and a 1e-8 tolerance. Islanding outages are found with connected components and are exact-only. A solve that converges onto the collapsed low-voltage branch (any bus below 0.5 pu) counts as non-converged. A flagged contingency whose solve does not converge is an alarm, never "safe".
- `dcpf`: DC power flow, PTDF and LODF. LODF post-outage flows are the linear baseline screen.
- `dataset`: operating points times N-1 outages. About 70 % of the non-islanding lines are outaged in training; the rest are held out for validation and test.
- `gnn`: message passing written from scratch (no graph library), with `index_add_` aggregation over 8 rounds with shared weights (the grid diameter is 6) and an edge readout MLP.
- `screen` and `report`: the two-stage screen and the comparison of DC at 1.0, DC with a margin, and the GNN.

## Quick start

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"

grid-outage-screener build-grid --out grid.json
grid-outage-screener simulate --grid grid.json --out scenarios.npz
grid-outage-screener train --grid grid.json --data scenarios.npz --out model.pt
grid-outage-screener screen --grid grid.json --data scenarios.npz --model model.pt
grid-outage-screener report --grid grid.json --data scenarios.npz --model model.pt

python scripts/demo.py     # the full comparison in one run
pytest -q
```

## Example output

`python scripts/demo.py` (the seconds column is the fastest of 3 repeats of each cycle, measured on a shared host with a load average near 300, so read it as a rough guide; see the note below the output):

```text
grid: 24 buses, 36 lines, diameter 6
train: 1920 scenarios, 249 with an overload
val: 240 scenarios, 19 with an overload
test: 360 scenarios, 32 with an overload
test loading MAE on held-out outages: 0.0083

Test cycle: 360 contingencies, 32 with an overloaded line
screen                          caught  missed   AC solves avoided   seconds
----------------------------------------------------------------------------
DC at 1.0                           13      19     287/360 (79.7%)     0.186
DC with margin 0.15                 28       4     253/360 (70.3%)     0.313
GNN (validation-calibrated)         32       0     234/360 (65.0%)     0.661
exact AC on everything                                           0     1.131

Missed by DC at 1.0
  op  outage  line  area  AC |S| load  AC |P| load  DC load
 103      11    17     1        1.010        1.008    0.975
 103      20    28     2        1.004        0.812    0.781
 103      21    30     2        1.006        0.928    0.951
 107       0    31    -1        1.028        1.014    0.826
 107      20    28     2        1.064        0.849    0.810
 115      20    28     2        1.113        0.876    0.828
 115      21    30     2        1.024        0.900    0.929
 117       0     1     0        1.021        1.006    0.952
 117      11    17     1        1.022        1.020    0.986
 117      20    28     2        1.091        0.867    0.826
 119       0     1     0        1.023        1.011    0.960
 119      11    17     1        1.027        1.025    0.989
 119      20    26     2        1.000        0.852    0.825
 125      20    28     2        1.114        0.881    0.836
 125      21    30     2        1.020        0.888    0.919
 127       0     6     0        1.016        0.993    0.886
 127      11    17     1        1.029        1.028    0.994
 127      20    28     2        1.098        0.880    0.844
 127      21    30     2        1.045        0.955    0.981

Missed by DC with margin 0.15
  op  outage  line  area  AC |S| load  AC |P| load  DC load
 103      20    28     2        1.004        0.812    0.781
 107      20    28     2        1.064        0.849    0.810
 119      20    26     2        1.000        0.852    0.825
 127      20    28     2        1.098        0.880    0.844

Missed by GNN (validation-calibrated): none
```

The DC screen at 1.0 misses overloads on lines 28 and 30 of the low power factor area (area 2): their |S| loading is above 1.0 while their active-power loading is below it. A 0.15 margin still misses four of them. The GNN flags all 32 overloaded contingencies and skips 65 % of the AC solves.

On time: the saving this demo demonstrates is the number of exact solves, not wall-clock. On a 24-bus grid an AC solve is already cheap, so the GNN screen (stage one plus 126 exact solves) is faster than exact AC on everything (360 solves) but slower than the DC screens, which have a near-free first stage. The seconds are from a host that was far from idle, so the exact figures will differ on quiet hardware and only the solve counts are exact; the wall-clock case for the GNN needs a grid where an AC solve is much more expensive than a forward pass.

## Design decisions

- **Exact LODF baseline.** The DC screen reproduces a DC re-solve with the line removed to 1e-9, so its misses come from the linear model, not from a bug. Trade-off: it is a fair but strong baseline, which makes the GNN's margin over it smaller than against a crude one.
- **The DC loading is an edge feature.** Each edge carries its LODF post-outage loading, so the GNN learns the AC correction instead of the whole flow redistribution. Trade-off: the surrogate depends on the DC solver at inference time, which is cheap.
- **Threshold from validation recall.** The threshold is the lowest validation overload score minus a margin, and is then applied to test unchanged. Trade-off: zero misses on test is not guaranteed for other data; the margin buys safety at the cost of more exact solves.
- **Held-out outages, not just held-out load.** Validation and test use outages never seen in training, so the model is judged on topologies it has not trained on. Trade-off: fewer outage examples for training.
- **Safe defaults.** Islanding outages (known from the topology) are always flagged, and a flagged solve that does not converge is an alarm. Convergence is read from the exact solve, not from the dataset: a real screen cannot know before solving that a case will not converge, so a skipped case that would not have converged is only counted afterwards (`skipped_nonconverged`, zero on the test cycle). Trade-off: a few extra exact solves.
- **Known limitation: no ablation without the DC feature.** The README's claim is that the GNN catches what the DC screen misses, but because the DC loading is an input the GNN is a learned refinement of the DC screen; a run without that feature, which would separate the two, is not included.
- **Permutation equivariance by construction.** The network never sees a bus index, only features and messages, so relabelling buses permutes the outputs.

## Testing

73 tests, all passing (`pytest -q`). They check the hand-computed 3-bus Ybus, AC convergence and power balance, AC against DC with r = 0, LODF against a DC re-solve, islanding detection, permutation equivariance, loading MAE on held-out outages (at most 0.03), zero missed test overloads with at least 60 % of AC solves avoided, a DC miss in the low power factor area, report reconciliation, seed reproducibility, a grid fingerprint check on loading scenarios, and clear CLI errors for missing files.

The suite was also run in a `python:3.12` Linux container on both aarch64 and x86_64 (the latter emulated), with the CI install command, when the suite had 69 tests: 69 passed on both, with test MAE 0.0080 and 0.0082, zero missed test overloads, and 64.7 % and 62.2 % of AC solves avoided (65.0 % in the demo output above, from macOS arm64). The GNN's float32 results differ slightly between platforms, so the avoided share moves by a few points but stays above the 60 % bar. Single-threaded CPU time for the suite was about 28 s on macOS arm64; the container runs were made on a busy host and took about 3 minutes of wall-clock, so the under-60 s figure is a measurement from an idle laptop only.

## Project layout

```text
src/grid_outage_screener/   grid, acpf, dcpf, dataset, gnn, screen, report, cli
scripts/demo.py             the three-screen comparison
tests/                      one file per module plus the CLI
.github/workflows/ci.yml    ruff, format check, pytest
```

## License

MIT
