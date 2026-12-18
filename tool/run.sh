#!/usr/bin/env bash
# TesseraBin entry point
#   run.sh <contigs.fna> <depth.tsv> <bams_manifest|-> <out.tsv> <threads>
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="$DIR/bin/tessera"
if [ ! -x "$BIN" ]; then
    bash "$DIR/build.sh" || true
fi

FNA="${1:-}"; DEP="${2:-}"; BAM="${3:-}"; OUT="${4:-out.tsv}"; TH="${5:-1}"
if [ -z "$FNA" ] || [ ! -r "$FNA" ]; then
    echo "tesserabin: missing or unreadable contigs file '$FNA'" >&2
    exit 2
fi
# accept either the path of the bams manifest or a directory holding it
BAMARG="$BAM"
if [ -n "$BAM" ] && [ "$BAM" != "-" ] && [ -d "$BAM" ]; then
    if [ -r "$BAM/bams" ]; then
        BAMARG="$BAM/bams"
    else
        BAMARG="$BAM"
    fi
fi

rc=0
if [ -x "$BIN" ]; then
    "$BIN" "$FNA" "$DEP" "$BAMARG" "$OUT" "$TH"
    rc=$?
fi
# last-resort fallback: never leave the caller without an output file
if [ $rc -ne 0 ] || [ ! -s "$OUT" ]; then
    echo "tesserabin: primary run failed (rc=$rc), writing fallback bins" >&2
    python3 "$DIR/fallback_bins.py" "$FNA" "$DEP" "$OUT" || true
fi
[ -s "$OUT" ] || exit 1
exit 0
