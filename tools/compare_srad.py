#!/usr/bin/env python3
"""
compare_srad.py - compare two srad output images pixel by pixel

  python3 tools/compare_srad.py srad_out.txt suite_out.txt [--tol 1e-4]

Both files in the format of OpenDwarfs' srad_out.txt: first line rows (or two lines rows,
cols if they differ), then one line of pixel values per row. The first file is the
reference (OpenDwarfs original, written with 5 decimals), the second the suite
(tools/srad_compare.cpp). Prints the largest and mean absolute difference and how many
pixels differ by more than the tolerance; exit code 0 if none does, 1 otherwise.

Tolerance: OpenDwarfs rounds to 5 decimals (error up to 5e-6); fp32 arithmetic in a
different order (host vs. GPU reduction for the region statistics, fused multiply-adds)
adds a little. The largest part comes from the reference itself: OpenDwarfs sums the region
statistics in float on the host (variance by cancellation), the suite in double. In a
numpy model of the original this gave up to 8e-5 after 10 steps (256 x 256), and 5e-6
(= rounding of the output) with double sums. 2e-4 leaves room for that.

Needs: python3 (no other packages).
"""

import argparse
import sys


def read_image(path):
    with open(path) as f:
        tokens = f.read().split()
    rows = int(tokens[0])
    rest = tokens[1:]
    # one header line if rows == cols, two otherwise: decide by the token count
    if len(rest) == rows * rows:
        cols = rows
    else:
        cols = int(rest[0])
        rest = rest[1:]
    if len(rest) != rows * cols:
        sys.exit(f"{path}: expected {rows} x {cols} = {rows * cols} values, found {len(rest)}")
    return rows, cols, [float(v) for v in rest]


def main():
    p = argparse.ArgumentParser(description="compare two srad output images pixel by pixel")
    p.add_argument("reference", help="OpenDwarfs srad_out.txt")
    p.add_argument("suite", help="output of tools/srad_compare.cpp")
    p.add_argument("--tol", type=float, default=2e-4, help="largest allowed absolute difference (default 2e-4)")
    a = p.parse_args()

    r1, c1, ref = read_image(a.reference)
    r2, c2, out = read_image(a.suite)
    if (r1, c1) != (r2, c2):
        sys.exit(f"size differs: {r1} x {c1} vs. {r2} x {c2}")

    diffs = [abs(x - y) for x, y in zip(ref, out)]
    worst = max(range(len(diffs)), key=diffs.__getitem__)
    above = sum(d > a.tol for d in diffs)
    print(f"image             {r1} x {c1} = {len(diffs)} pixels")
    print(f"value range       reference {min(ref):.5f} ... {max(ref):.5f}")
    print(f"max |difference|  {diffs[worst]:.3g} at row {worst // c1}, col {worst % c1} "
          f"({ref[worst]:.6f} vs. {out[worst]:.6f})")
    print(f"mean |difference| {sum(diffs) / len(diffs):.3g}")
    print(f"pixels > {a.tol:g}    {above}")
    print("PASS" if above == 0 else "FAIL")
    return 0 if above == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
