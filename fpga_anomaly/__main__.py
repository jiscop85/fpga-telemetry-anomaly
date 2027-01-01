"""`python -m fpga_anomaly`: train, export, simulate, synthesise, report."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from . import golden

ROOT = Path(__file__).resolve().parents[1]
URL = "https://zenodo.org/records/15108715/files/segments.csv?download=1"
MD5 = "72f109630abb933a386106897a631188"


def tool(name, fallback):
    found = os.environ.get(name.upper()) or shutil.which(name) or fallback
    if not Path(found).exists():
        sys.exit(f"{name} not found; install Icarus Verilog or set {name.upper()}")
    return found


def load(data):
    path = data / "segments.csv"
    if not path.exists():
        data.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    if hashlib.md5(path.read_bytes()).hexdigest() != MD5:
        sys.exit(f"checksum mismatch for {path}")
    return pd.read_csv(path, parse_dates=["timestamp"])


def make_model(trees, depth):
    return GradientBoostingClassifier(
        n_estimators=trees, max_depth=depth, learning_rate=0.1,
        subsample=0.8, random_state=0)


def cross_validate(X, y, trees, depth):
    """Out-of-fold integer scores (so the threshold matches the hardware)."""
    scores = np.zeros(len(y))
    for seed in range(3):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            rom = golden.export_trees(make_model(trees, depth).fit(X[a], y[a]), depth)
            scores[b] += [golden.predict(x, *rom, depth) for x in X[b]]
    return scores / 3


def build(rom, trees, depth, threshold, out):
    nodes, leaves, base = rom
    (out / "nodes.hex").write_text("".join(f"{(f << 10) | t:04x}\n" for f, t in nodes))
    (out / "leaves.hex").write_text("".join(f"{v & 0xffff:04x}\n" for v in leaves))
    (out / "params.vh").write_text(
        f"`define TREES {trees}\n`define DEPTH {depth}\n"
        f"`define BASE 24'sd{base}\n`define THRESHOLD 24'sd{threshold}\n"
        .replace("24'sd-", "-24'sd"))


def simulate(streams, out):
    with open(out / "stimulus.txt", "w") as fh:
        for segment, (values, gaps, channel, sampling) in streams.items():
            for i, (v, g) in enumerate(zip(values, gaps)):
                fh.write(f"{segment} {channel} {sampling} {v} {g} {int(i == len(values) - 1)}\n")
    subprocess.run([tool("iverilog", "F:/tools/iverilog/bin/iverilog.exe"), "-g2012",
                    "-I", str(out), "-o", "sim.vvp", str(ROOT / "rtl/detector.v"),
                    str(ROOT / "tb/tb_detector.v")], cwd=out, check=True)
    subprocess.run([tool("vvp", "F:/tools/iverilog/bin/vvp.exe"), "sim.vvp"],
                   cwd=out, check=True, stdout=subprocess.DEVNULL)
    return np.loadtxt(out / "response.txt", dtype=np.int64)


def synthesise(out):
    """Open-source flow for a Lattice ECP5-25: resources and timing estimate."""
    import yowasp_nextpnr_ecp5
    import yowasp_yosys
    shutil.copy(ROOT / "rtl/detector.v", out / "detector.v")
    code = yowasp_yosys.run_yosys(
        ["-q", "-p", "read_verilog -I. detector.v; synth_ecp5 -top detector "
                     "-json synth.json"])
    if code:
        sys.exit("synthesis failed")
    code = yowasp_nextpnr_ecp5.run_nextpnr_ecp5(
        ["--25k", "--package", "CABGA381", "--json", "synth.json", "--freq", "50",
         "--timing-allow-fail", "--log", "pnr.log", "-q"])
    if code:
        sys.exit("place and route failed")
    log = (out / "pnr.log").read_text()
    used = {k: int(v) for k, v in re.findall(
        r"(TRELLIS_COMB|TRELLIS_FF|DP16KD|MULT18X18D):\s+(\d+)/", log)}
    fmax = float(re.findall(r"Max frequency for clock.*?: ([\d.]+) MHz", log)[-1])
    return used, fmax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-synth", action="store_true")
    args = parser.parse_args()
    out, results = ROOT / "build", ROOT / "results"
    out.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)

    samples = load(ROOT / "data")
    meta = samples.groupby("segment")[["anomaly", "train"]].first()
    train = meta.train.to_numpy() == 1
    y = meta.anomaly.to_numpy()
    streams = golden.quantise(samples, meta.index[train])
    X = golden.feature_table(streams).to_numpy()

    grid = {}
    for trees in (32, 64, 128):
        for depth in (3, 4):
            oof = cross_validate(X[train], y[train], trees, depth)
            cuts = np.unique(oof)
            f1 = [f1_score(y[train], oof >= c) for c in cuts]
            grid[(trees, depth)] = (average_precision_score(y[train], oof),
                                    max(f1), int(round(cuts[int(np.argmax(f1))])))
            print(f"trees={trees} depth={depth} CV AUC-PR={grid[(trees, depth)][0]:.4f}")
    # Smallest model within 0.003 of the best cross-validated AUC-PR.
    best = max(v[0] for v in grid.values())
    trees, depth = min((k for k, v in grid.items() if v[0] >= best - 0.003),
                       key=lambda k: k[0] * 2**k[1])
    threshold = grid[(trees, depth)][2]

    model = make_model(trees, depth).fit(X[train], y[train])
    rom = golden.export_trees(model, depth)
    build(rom, trees, depth, threshold, out)
    print("Simulating the RTL on all segments...")
    response = simulate(streams, out)
    expected = np.array([golden.predict(x, *rom, depth) for x in X])
    mismatches = int((response[:, 1] != expected).sum()
                     + (response[:, 4:] != X).any(axis=1).sum())
    if mismatches or len(response) != len(X):
        sys.exit(f"RTL differs from the reference model ({mismatches})")

    predicted = response[~train, 2]
    latency = response[:, 3]
    report = {
        "trees": trees, "depth": depth, "threshold": threshold,
        "segments_simulated": len(X), "mismatches": mismatches,
        "test_f1": f1_score(y[~train], predicted),
        "test_precision": precision_score(y[~train], predicted),
        "test_recall": recall_score(y[~train], predicted),
        "test_auc_pr": average_precision_score(y[~train], response[~train, 1]),
        "test_auc_pr_float": average_precision_score(
            y[~train], model.predict_proba(X[~train])[:, 1]),
        "latency_cycles_min": int(latency.min()), "latency_cycles_max": int(latency.max()),
    }
    if not args.no_synth:
        previous = os.getcwd()
        os.chdir(out)
        try:
            used, fmax = synthesise(out)
        finally:
            os.chdir(previous)
        report.update(fmax_mhz=fmax, resources=used,
                      latency_us_at_fmax=round(report["latency_cycles_max"] / fmax, 2))
    (results / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
