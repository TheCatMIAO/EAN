#!/usr/bin/env bash
# Download OGB graph-property MoleculeNet datasets (CSV/SMILES bundle, no PyG dep).
#
# Why this instead of pip install ogb?
#   - pip behind corporate proxy may fail
#   - We only need mol.csv.gz (SMILES + labels) and split/scaffold/*.csv.gz
#   - The "raw" / "processed" PyG graph features are not needed — we featurize ourselves
#
# Source: https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/{name}.zip
#
# After this script: each dataset has:
#   data/external/ogb/<name>/mapping/mol.csv.gz       (SMILES + labels + mol_id)
#   data/external/ogb/<name>/split/scaffold/train.csv.gz, valid.csv.gz, test.csv.gz
# (We delete raw/ and processed/ to save space — they contain PyG-format graph
#  edges that we don't use.)

set -e

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DEST_DIR="${ROOT_DIR}/data/external/ogb"
BASE_URL="https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download"
FORCE=0
KEEP_RAW=0

for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --keep-raw) KEEP_RAW=1 ;;
    *) echo "Unknown arg: $arg"; exit 1 ;;
  esac
done

mkdir -p "${DEST_DIR}"
cd "${DEST_DIR}"

# OGB url slug → MoleculeNet dataset shortname
DATASETS=(
  "bbbp"      "bace"     "hiv"
  "tox21"     "toxcast"  "sider"
  "clintox"   "muv"
  "esol"      "freesolv" "lipophilicity"
)
# NOTE: OGB names "lipo" as "lipophilicity" in URL slug; the directory still
# becomes `lipophilicity/` after extraction. Downstream loader accepts both
# the `lipo` and `lipophilicity` short names — see ogb_loader.py.

download_one() {
  local name="$1"
  local url="${BASE_URL}/${name}.zip"
  local zip="${DEST_DIR}/${name}.zip"
  local dir="${DEST_DIR}/${name}"

  if [[ -d "${dir}/mapping" && -d "${dir}/split/scaffold" && "${FORCE}" -eq 0 ]]; then
    printf "  [skip] %-12s — already extracted\n" "${name}"
    return 0
  fi

  printf "  [get ] %-12s ... " "${name}"
  if ! curl -sSL --fail --max-time 600 -o "${zip}.part" "${url}"; then
    echo "ERROR (curl)"
    rm -f "${zip}.part"
    return 1
  fi
  mv "${zip}.part" "${zip}"
  local sz
  sz=$(stat -c%s "${zip}" 2>/dev/null || stat -f%z "${zip}")
  printf "OK (%d bytes), unzipping ... " "${sz}"

  rm -rf "${dir}"
  if ! unzip -q -o "${zip}" -d "${DEST_DIR}"; then
    echo "ERROR (unzip)"
    return 1
  fi
  rm -f "${zip}"

  # Trim disk: keep only mapping/ and split/ (we featurize from SMILES ourselves)
  if [[ "${KEEP_RAW}" -eq 0 ]]; then
    rm -rf "${dir}/raw" "${dir}/processed"
  fi
  echo "done"
}

echo "Downloading OGB MoleculeNet 11 datasets → ${DEST_DIR}"
echo

ok=0
fail=0
for name in "${DATASETS[@]}"; do
  if download_one "${name}"; then
    ok=$((ok + 1))
  else
    fail=$((fail + 1))
  fi
done

echo
echo "=== Summary ==="
echo "  Success: ${ok}/${#DATASETS[@]}"
echo "  Failed : ${fail}/${#DATASETS[@]}"
echo
echo "=== Resulting structure ==="
for name in "${DATASETS[@]}"; do
  if [[ -f "${DEST_DIR}/${name}/mapping/mol.csv.gz" ]]; then
    mol_rows=$(zcat "${DEST_DIR}/${name}/mapping/mol.csv.gz" | wc -l)
    tr_rows=$(zcat "${DEST_DIR}/${name}/split/scaffold/train.csv.gz" 2>/dev/null | wc -l)
    va_rows=$(zcat "${DEST_DIR}/${name}/split/scaffold/valid.csv.gz" 2>/dev/null | wc -l)
    te_rows=$(zcat "${DEST_DIR}/${name}/split/scaffold/test.csv.gz" 2>/dev/null | wc -l)
    printf "  %-12s mol=%-6d  train/valid/test = %d/%d/%d\n" \
      "${name}" $((mol_rows - 1)) "${tr_rows}" "${va_rows}" "${te_rows}"
  fi
done
echo
echo "Done."
