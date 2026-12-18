#!/usr/bin/env bash
# TesseraBin build: compiles the C++ sources into bin/tessera and self-tests the
# resulting binary before keeping it.  A -march=native build is only kept if it
# actually runs the numeric kernels on this machine; otherwise the build falls
# back to the baseline instruction set (the hot kernels are runtime-dispatched).
set -eu
cd "$(dirname "$0")"
mkdir -p bin
rm -f bin/tessera bin/tessera.tmp
SRC="src/util.cpp src/io.cpp src/features.cpp src/knn.cpp src/graph.cpp src/bam.cpp src/bgzf.cpp src/links.cpp src/louvain.cpp src/refine.cpp src/main.cpp"
COMMON="-O3 -std=c++17 -fopenmp -funroll-loops -w"
THREADS="${TESTBUILD_THREADS:-2}"

mk_testdata() {
    local d="$1"
    mkdir -p "$d"
    : > "$d/contigs.fna"
    python3 - "$d" <<'PY'
import os, random, sys
d = sys.argv[1]
random.seed(7)
motifs = [
    "ACGTACGGTACGTACCGT", "TTGACCAGTCAGTTCAGG", "ACACGCGTGTACGCGTAC",
    "GGTTCAGGCATTGCAAGC", "CATGCATGCAAAAGCGCT", "TTTGGCCCAAAGGCTTTG",
    "ACGTACGTGCCATGCATG", "GGCCAAGGTTACCGGAAC",
]
with open(os.path.join(d, "contigs.fna"), "w") as f, open(os.path.join(d, "depth.tsv"), "w") as g:
    g.write("contigName\tcontigLen\ttotalAvgDepth\tA.bam\tA.bam-var\tB.bam\tB.bam-var\n")
    for i in range(8):
        m = motifs[i]
        seq = "".join(random.choice(m) for _ in range(6000))
        f.write(">st%d\n" % i)
        for j in range(0, len(seq), 60):
            f.write(seq[j:j + 60] + "\n")
        d1 = 5.0 + 3.0 * i
        d2 = 9.0 + 1.5 * i
        g.write("st%d\t%d\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\n"
                % (i, len(seq), d1 + d2, d1, d1 * 1.1, d2, d2 * 1.1))
    g.close()
PY
    printf -- '-\n' > "$d/bams"
}

try_build() {                       # $1 = extra flags, $2 = output name
    local out="bin/$2"
    if ! g++ $COMMON $1 -o "$out" $SRC -lm 2>/dev/null; then
        rm -f "$out"
        return 1
    fi
    # self test: run the whole pipeline on 8 synthetic contigs, which exercises
    # the k-mer counter, the vector kernels, Louvain and the refinement model.
    # Without python3 available at build time, fall back to the ISA probe.
    local td="bin/selftest"
    if command -v python3 > /dev/null 2>&1; then
        rm -rf "$td"
        mk_testdata "$td" || { rm -f "$out"; return 1; }
        if "$out" "$td/contigs.fna" "$td/depth.tsv" "$td/bams" "$td/out.tsv" "$THREADS" > /dev/null 2>&1; then
            rm -rf "$td"
            return 0
        fi
        rm -rf "$td"
    else
        if "$out" --probe > /dev/null 2>&1; then
            return 0
        fi
    fi
    rm -f "$out"
    return 1
}

if try_build "-march=native" tessera; then
    echo "built with -march=native"
elif try_build "" tessera; then
    echo "built for the baseline instruction set"
else
    echo "TesseraBin build failed" >&2
    exit 1
fi
test -x bin/tessera
ls -l bin/tessera
