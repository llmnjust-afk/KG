#!/usr/bin/env bash
# Fetch and convert the Wikipedia Articles-for-Deletion corpus (real data).
#
# The corpus (384 MB zip) is NOT stored in this repository: it is CC BY-SA and
# served by ConvoKit, so it is downloaded on demand instead of redistributed.
# Whole pipeline is offline after this one download.
#
#   bash scripts/fetch_afd.sh [max_discussions]     # default 400
#
set -euo pipefail
cd "$(dirname "$0")/.."

URL="https://zissou.infosci.cornell.edu/convokit/datasets/wiki-articles-for-deletion-corpus/wiki-articles-for-deletion-corpus.zip"
EXPECTED_BYTES=401810632
MAX_DISCUSSIONS="${1:-400}"

mkdir -p raw data
if [ ! -f raw/afd.zip ]; then
  echo "downloading corpus (~384 MB, one time)"
  curl -fsSL --retry 3 -o raw/afd.zip "$URL"
fi

actual=$(stat -c%s raw/afd.zip)
if [ "$actual" != "$EXPECTED_BYTES" ]; then
  echo "size mismatch: got $actual, expected $EXPECTED_BYTES" >&2
  echo "delete raw/afd.zip and retry" >&2
  exit 1
fi

# Only the utterance stream is needed by the adapter.
unzip -o -q raw/afd.zip 'wiki-articles-for-deletion-corpus/utterances.jsonl' -d raw/

kgor import-afd \
  --src raw/wiki-articles-for-deletion-corpus \
  --out data/afd \
  --min-votes 10 \
  --max-discussions "$MAX_DISCUSSIONS"

echo "corpus written to data/afd (git-ignored). Next:"
echo "  kgor audit --config configs/default.yaml --data data/afd --graph cache/afd/graph.pkl"
echo "  kgor run   --config configs/default.yaml --data data/afd --graph cache/afd/graph.pkl \\"
echo "             --methods all --scene all --run-name afd2"
