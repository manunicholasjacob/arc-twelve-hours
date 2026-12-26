"""How the grid hashes in data/ are made, and a check against the published solutions.

Two rules are used. Both keep the first 16 hexadecimal digits (64 bits), with no salt.

profile_hash  `truth` and `preds` in data/profile_*.json
              SHA-256 over one byte for the height, one byte for the width, then one byte per cell
              (0 to 9), row by row.
trace_hash    `hash` in the traces and in ttt_sweep.jsonl, and the attempts in
              reference_submission.json
              SHA-1 over the text "(height, width)" followed by one byte per cell, row by row.

With arc-agi_evaluation_solutions.json (see README.md) placed in data/:

    python src/grid_hash.py
"""
from __future__ import annotations

import hashlib
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = lambda f: os.path.join(HERE, "data", f)


def cells(grid):
    return bytes(int(v) for row in grid for v in row)


def profile_hash(grid):
    return hashlib.sha256(bytes([len(grid), len(grid[0])]) + cells(grid)).hexdigest()[:16]


def trace_hash(grid):
    return hashlib.sha1(f"({len(grid)}, {len(grid[0])})".encode() + cells(grid)).hexdigest()[:16]


def main():
    sol = json.load(open(D("arc-agi_evaluation_solutions.json")))
    for f in ("profile_evaluation_cap60000_d3.json", "profile_evaluation_deep_d4.json"):
        pairs = [(t, profile_hash(sol[p["task_id"]][i])) for p in json.load(open(D(f)))
                 for i, t in enumerate(p["truth"])]
        print(f"{f}: {sum(a == b for a, b in pairs)} of {len(pairs)} hashes match the published solutions")
    want = {(k, i): trace_hash(g) for k, v in sol.items() for i, g in enumerate(v)}
    n = bad = 0
    for r in json.load(open(D("reference_full_trace.json")))["records"]:
        for b in r.get("batches", []):
            for c in b["cands"]:
                n += 1
                bad += (c["hash"] == want[r["key"], c["test_idx"]]) != bool(c["correct"])
    print(f"reference_full_trace.json: {n} candidates, {bad} correctness flags disagree with the hashes")


if __name__ == "__main__":
    main()
