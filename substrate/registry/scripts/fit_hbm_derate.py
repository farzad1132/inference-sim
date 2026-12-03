#!/usr/bin/env python3
"""Fit `hbm_derate` for a part from AISimulate's measured memory-bound GEMMs.

WHAT IT MEASURES. `hbm_derate` is the fraction of the catalog's datasheet bandwidth a real
weight stream reaches; the kernel reads weights and KV at BwPeak x hbm_derate
(substrate/kernel/new.go, k.hbmBytesPerSecond). A dense linear with 1-8 token rows reads its
whole weight matrix and does almost no arithmetic, so weight bytes / latency is the rate the
part streams at. The fit is the median of that rate over AISimulate's bf16 and per-channel
fp8 linears (cuBLAS and CUTLASS scaled-mm), divided by the datasheet bandwidth.

WHICH ROWS.
  * m <= 8: memory-bound; at 8 rows an fp8 GEMM does 16 FLOP per weight byte, far under the
    part's ridge point.
  * weight bytes >= 256 MB: twice the part's 128 MB L2, so the stream comes from DRAM. Smaller
    matrices partly hit L2 and read faster than DRAM can (fp8_block and nvfp4 rows reach
    3 TB/s at 32 MB, above the 1.597 TB/s datasheet).
  * bf16 and fp8 only: block-scaled fp8 (DeepGEMM) and nvfp4 linears do extra per-block
    work at low M and do not stream at the DRAM rate, so they measure the kernel, not memory.

HELD OUT. The fp8 grouped MoE kernel (FlashInfer CUTLASS) at one token, balanced routing:
it reads top_k experts' gate/up/down weights (3 x hidden x inter bytes each) and nothing
else of size. A different kernel and a different access pattern; its median streaming rate
is reported against the fitted one. The gate was declared before the run: within 10%.

Usage (AISIMULATE_DATA = the root holding <sku>/gemm/vllm/<version>/):
    python scripts/fit_hbm_derate.py            # print the fit
    python scripts/fit_hbm_derate.py --write    # rewrite the part's hbm_derate entry
    python scripts/fit_hbm_derate.py --check    # exit 1 if the entry differs from the fit
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SET_PATH = HERE.parent / "coefficients" / "cost-model-primitives.yaml"
DATA = os.environ.get("AISIMULATE_DATA", "")

# sku -> (registry chip, vLLM version directory, datasheet TB/s from the catalog, L2 bytes)
PARTS = {
    "rtx_pro_6000_server": ("rtx6000pro-server", "0.32.0", 1.597, 128 << 20),
}
BYTES_PER_WEIGHT = {"bfloat16": 2.0, "fp8": 1.0}
MAX_M = 8
GATE = 0.10


def fit(sku: str) -> dict:
    chip, version, peak_tbs, l2 = PARTS[sku]
    root = Path(DATA) / sku
    g = pd.read_parquet(root / "gemm" / "vllm" / version / "gemm_perf.parquet")
    g = g[(g.m <= MAX_M) & g.gemm_dtype.isin(BYTES_PER_WEIGHT)].copy()
    g["bytes"] = g.n * g.k * g.gemm_dtype.map(BYTES_PER_WEIGHT)
    g = g[g.bytes >= 2 * l2]
    rates = (g.bytes / (g.latency * 1e-3) / 1e12).tolist()  # latency is in ms

    m = pd.read_parquet(root / "moe" / "vllm" / version / "moe_perf.parquet")
    m = m[(m.moe_dtype == "fp8") & (m.num_tokens == 1) & (m.distribution == "balanced")
          & (m.moe_tp_size == 1) & (m.moe_ep_size == 1)].copy()
    m["bytes"] = m.topk * 3 * m.hidden_size * m.inter_size * 1.0
    m = m[m.bytes >= 2 * l2]
    held = (m.bytes / (m.latency * 1e-3) / 1e12).tolist()

    rate = statistics.median(rates)
    q = statistics.quantiles(rates, n=10)
    held_rate = statistics.median(held) if held else float("nan")
    return {
        "chip": chip, "version": version, "peak": peak_tbs, "rate": rate,
        "p10": q[0], "p90": q[-1], "n": len(rates), "derate": round(rate / peak_tbs, 3),
        "held_rate": held_rate, "held_n": len(held),
        "held_ratio": held_rate / rate if held else float("nan"),
        "sku": sku,
    }


def entry(r: dict) -> str:
    return f"""  - hbm_derate:
      value: {r['derate']}
      units: dimensionless
      method: measured
      fitted: true
      scope: {{hardware: [{r['chip']}]}}
      sources:
        - {{kind: model, cite: "NVIDIA AISimulate systems/data/{r['sku']}/gemm/vllm/{r['version']}/gemm_perf.parquet, {r['n']} memory-bound bf16 and fp8 linear rows", role: primary}}
      rationale: >
        The fraction of datasheet bandwidth a weight stream reaches on this part: {r['rate']:.3f} TB/s of {r['peak']} TB/s. Median weight bytes / latency over vLLM {r['version']}'s bf16 and per-channel fp8 linears with at most {MAX_M} token rows and at least 256 MB of weights (twice the 128 MB L2, so the stream comes from DRAM); 10th-90th percentile {r['p10']:.3f}-{r['p90']:.3f} TB/s. Block-scaled fp8 and nvfp4 linears are left out: at low M they do per-block work and do not stream at the DRAM rate. HELD OUT: the fp8 FlashInfer CUTLASS grouped MoE at one token, balanced, top_k experts' weights read once ({r['held_n']} shapes above 256 MB) streams at {r['held_rate']:.3f} TB/s, {r['held_ratio']:.3f}x the fitted rate (gate: within {GATE:.0%}, declared before the run). Replaces NVIDIA's descriptor factor 0.8, which its system file applies to 1.792 TB/s, the Workstation Edition's bandwidth; applied to this part's 1.597 TB/s it left 1.278 TB/s, below every measured stream. Reproduce with scripts/fit_hbm_derate.py.
"""


ENTRY_RE = r"(  # --- {chip} \([^)]*\) ---\n)  - hbm_derate:\n(?:      .*\n|        .*\n)+?(?=  - )"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sku", default="rtx_pro_6000_server", choices=sorted(PARTS))
    a = ap.parse_args()
    if not DATA:
        sys.exit("set AISIMULATE_DATA to the directory holding <sku>/gemm/vllm/<version>/")
    r = fit(a.sku)
    print(f"{r['chip']}: {r['rate']:.3f} TB/s of {r['peak']} -> hbm_derate {r['derate']} "
          f"({r['n']} rows, p10-p90 {r['p10']:.3f}-{r['p90']:.3f}); held out MoE "
          f"{r['held_rate']:.3f} TB/s ({r['held_n']} shapes), ratio {r['held_ratio']:.3f}")
    gate_ok = abs(r["held_ratio"] - 1) <= GATE
    if not gate_ok:
        print(f"held-out gate failed: ratio {r['held_ratio']:.3f} outside 1 +/- {GATE}",
              file=sys.stderr)
    if not (a.write or a.check):
        return 0 if gate_ok else 1
    text = SET_PATH.read_text()
    pat = re.compile(ENTRY_RE.format(chip=re.escape(r["chip"])))
    hit = pat.search(text)
    if not hit:
        sys.exit(f"no hbm_derate entry right after the '# --- {r['chip']}' header in {SET_PATH}")
    new = text[:hit.start()] + hit.group(1) + entry(r) + text[hit.end():]
    if a.check:
        if new != text:
            print(f"{SET_PATH.name}: {r['chip']} hbm_derate differs from the fit", file=sys.stderr)
            return 1
        return 0 if gate_ok else 1
    if not gate_ok:
        return 1
    SET_PATH.write_text(new)
    print(f"wrote {SET_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
