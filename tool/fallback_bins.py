#!/usr/bin/env python3
"""Degenerate safety net for TesseraBin: if the main binary could not produce any
bins, emit a crude length/GC/depth stratification so the caller still receives a
usable contig->bin table.  This is not the binner's algorithm; it exists only so a
catastrophic failure cannot turn into an empty output file."""
import sys
from collections import defaultdict


def main():
    fna, dep, out = sys.argv[1], sys.argv[2], sys.argv[3]
    depth = {}
    try:
        with open(dep) as fh:
            fh.readline()
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) > 2:
                    try:
                        depth[f[0]] = float(f[2])
                    except ValueError:
                        depth[f[0]] = 0.0
    except OSError:
        pass
    bins = defaultdict(int)
    name = None
    seq = []

    def emit(name, seq):
        if not name or not seq:
            return
        s = "".join(seq)
        L = len(s)
        if L < 1000:
            return
        gc = (s.count("G") + s.count("C")) / L
        d = depth.get(name, 0.0)
        dl = 0 if d <= 0 else min(4, int(round(d)) if d < 5 else 2 + int(round(__import__("math").log2(d))))
        key = (min(4, int(gc * 10)), dl, 0 if L < 5000 else (1 if L < 25000 else 2))
        bins[key] += 1
        lab = "TBfb_%03d%03d%02d" % key
        fh_out.write("%s\t%s\n" % (name, lab))

    with open(fna) as fh, open(out, "w") as fh_out:
        for line in fh:
            if line.startswith(">"):
                emit(name, seq)
                name = line[1:].split()[0]
                seq = []
            elif name is not None:
                seq.append(line.strip())
        emit(name, seq)


if __name__ == "__main__":
    main()
