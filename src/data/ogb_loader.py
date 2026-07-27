"""OGB MoleculeNet loader.

Reads OGB's frozen ``mapping/mol.csv.gz`` (SMILES + labels) plus
``split/scaffold/{train,valid,test}.csv.gz`` (row-index lists) and produces
``MoleculeDataset[DataRecord]`` with the canonical OGB split written into
``metadata['split_tag']``.

Pair this loader with ``PredefinedSplitter(split_column='split_tag')`` to get
byte-for-byte the OGB scaffold split that Uni-Mol / MoleBLEND / GraphMVP etc.
use in their MoleculeNet evaluation — the only way to make our numbers
directly comparable with theirs.

YAML usage::

    dataset:
      type: OGBMolBenchmark
      params:
        name: bbbp                      # or "ogbg-molbbbp", or "lipophilicity"
        task_type: classification       # default 'regression'
        # target_cols: [p_np]           # optional — defaults to "all columns
        #                                  except smiles/mol_id"
    splitter:
      type: PredefinedSplitter
      params:
        split_column: split_tag
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Union

import numpy as np
import pandas as pd
from rdkit import Chem

from src.core.registry import DATASETS
from src.data.base import BaseLoader
from src.data.structures import DataRecord, MoleculeDataset

logger = logging.getLogger(__name__)


# Canonical OGB MoleculeNet datasets (URL slug = directory name on disk).
# Accept both the short OGB slug and the "ogbg-mol*" alias for ergonomics.
_OGB_ALIASES = {
    "ogbg-molbbbp": "bbbp",
    "ogbg-molbace": "bace",
    "ogbg-molhiv": "hiv",
    "ogbg-moltox21": "tox21",
    "ogbg-moltoxcast": "toxcast",
    "ogbg-molsider": "sider",
    "ogbg-molclintox": "clintox",
    "ogbg-molmuv": "muv",
    "ogbg-molpcba": "pcba",
    "ogbg-molesol": "esol",
    "ogbg-molfreesolv": "freesolv",
    "ogbg-mollipo": "lipophilicity",
    # OGB ships "lipo" as "lipophilicity" — accept both.
    "lipo": "lipophilicity",
}

OGB_MOLECULENET_DATASETS = {
    "bbbp", "bace", "hiv", "tox21", "toxcast", "sider",
    "clintox", "muv", "pcba", "esol", "freesolv", "lipophilicity",
}

# All OGB MoleculeNet datasets ship a `mol_id` column in mapping/mol.csv.gz —
# usually a string (IUPAC name, ChEMBL id, etc.), occasionally an integer.
# We default id_col='mol_id' so it is EXCLUDED from auto-inferred target_cols
# (otherwise FreeSolv's IUPAC-name `mol_id` would be parsed as a float target).
DEFAULT_ID_COL = "mol_id"


@DATASETS.register("OGBMolBenchmark")
class OGBMolBenchmarkLoader(BaseLoader):
    """Load an OGB MoleculeNet dataset with its canonical scaffold split.

    Each returned ``DataRecord`` carries ``metadata['split_tag']`` ∈
    {``train``, ``valid``, ``test``}, plus ``metadata['ogb_idx']`` (the
    original 0-based row index in ``mapping/mol.csv.gz``) for traceability.
    """

    def __init__(
        self,
        name: str,
        data_root: str = "data/external/ogb",
        task_type: str = "regression",
        target_cols: Optional[Union[str, List[str]]] = None,
        smiles_col: str = "smiles",
        id_col: Optional[str] = None,
        inference_mode: bool = False,
    ):
        short = _OGB_ALIASES.get(name.lower(), name.lower())
        if short not in OGB_MOLECULENET_DATASETS:
            raise ValueError(
                f"Unknown OGB dataset '{name}'. "
                f"Valid: {sorted(OGB_MOLECULENET_DATASETS)} "
                f"(aliases also accepted: {sorted(_OGB_ALIASES)})"
            )

        self.short_name = short
        self.data_root = data_root
        self.task_type = task_type
        self.target_cols = target_cols
        self.smiles_col = smiles_col
        self.id_col = id_col if id_col is not None else DEFAULT_ID_COL

        self.mol_csv_path = os.path.join(data_root, short, "mapping", "mol.csv.gz")
        self.split_dir = os.path.join(data_root, short, "split", "scaffold")

        # BaseLoader validates ``path`` — use the mol csv as the canonical path.
        super().__init__(path=self.mol_csv_path, inference_mode=inference_mode)

        if not os.path.isdir(self.split_dir):
            raise FileNotFoundError(
                f"OGB split directory not found: {self.split_dir}\n"
                f"Hint: run `bash scripts/download_ogb_moleculenet.sh` first."
            )

    # ------------------------------------------------------------------ #

    def _read_split_indices(self) -> dict:
        """Return {'train': set[int], 'valid': set[int], 'test': set[int]}."""
        out = {}
        for tag in ("train", "valid", "test"):
            path = os.path.join(self.split_dir, f"{tag}.csv.gz")
            idx_series = pd.read_csv(path, header=None).iloc[:, 0]
            out[tag] = set(int(i) for i in idx_series.tolist())
        return out

    def _resolve_target_cols(self, df: pd.DataFrame) -> List[str]:
        """Pick label columns: explicit ``target_cols`` wins; otherwise
        auto-infer as `all columns except {smiles, id}`."""
        if self.target_cols is not None:
            cols = (
                [self.target_cols]
                if isinstance(self.target_cols, str)
                else list(self.target_cols)
            )
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise ValueError(
                    f"target_cols not found in {self.mol_csv_path}: {missing}\n"
                    f"Available columns: {list(df.columns)}"
                )
            return cols

        skip = {self.smiles_col}
        if self.id_col:
            skip.add(self.id_col)
        cols = [c for c in df.columns if c not in skip]
        if not cols:
            raise ValueError(
                f"No target columns left after dropping {skip} from "
                f"{list(df.columns)}"
            )
        return cols

    # ------------------------------------------------------------------ #

    def load(self) -> MoleculeDataset:
        self._log_load_start()

        df = pd.read_csv(self.mol_csv_path)
        if self.smiles_col not in df.columns:
            raise ValueError(
                f"SMILES column '{self.smiles_col}' not in {self.mol_csv_path}. "
                f"Available: {list(df.columns)}"
            )

        target_cols = self._resolve_target_cols(df)
        split_idx = self._read_split_indices()

        # Sanity: every OGB row should land in exactly one of train/valid/test
        total_tagged = sum(len(s) for s in split_idx.values())
        if total_tagged != len(df):
            logger.warning(
                "OGB %s: split index count %d != mol.csv rows %d "
                "(remaining rows tagged 'unknown')",
                self.short_name, total_tagged, len(df),
            )

        records: List[DataRecord] = []
        skipped_smiles = 0
        skipped_invalid_smiles = 0
        skipped_target = 0

        for idx, row in df.iterrows():
            smi = row[self.smiles_col]
            if pd.isna(smi) or smi == "":
                skipped_smiles += 1
                continue
            smi = str(smi).strip()
            try:
                valid_molecule = Chem.MolFromSmiles(smi) is not None
            except Exception:
                valid_molecule = False
            if not valid_molecule:
                skipped_invalid_smiles += 1
                continue

            # mol_id: stable string. Prefer csv-supplied id, else OGB row index.
            if self.id_col and self.id_col in df.columns and not pd.isna(row[self.id_col]):
                mol_id = str(row[self.id_col])
            else:
                mol_id = str(idx)

            # Target (single col → scalar, multi col → np.ndarray of float).
            target_val = None
            if not self.inference_mode:
                try:
                    raw = row[target_cols].values.astype(float)
                    target_val = float(raw[0]) if len(target_cols) == 1 else raw
                except Exception as e:
                    logger.warning(
                        "OGB %s row %d: target parse error (%s) — skipping",
                        self.short_name, idx, e,
                    )
                    skipped_target += 1
                    continue

            # Resolve OGB split tag.
            if idx in split_idx["train"]:
                tag = "train"
            elif idx in split_idx["valid"]:
                tag = "valid"
            elif idx in split_idx["test"]:
                tag = "test"
            else:
                tag = "unknown"

            metadata = {
                "split_tag": tag,
                "ogb_idx": int(idx),
                "ogb_dataset": self.short_name,
            }
            # Stash any leftover csv columns (e.g. iupac, mol_id) for downstream traceability
            for c in df.columns:
                if c not in target_cols and c != self.smiles_col:
                    metadata.setdefault(c, row[c])

            records.append(
                DataRecord(
                    smiles=smi,
                    mol_id=mol_id,
                    target=target_val,
                    metadata=metadata,
                )
            )

        if skipped_smiles or skipped_invalid_smiles or skipped_target:
            logger.info(
                "OGB %s: skipped %d empty SMILES, %d invalid SMILES, "
                "%d unparsable targets",
                self.short_name,
                skipped_smiles,
                skipped_invalid_smiles,
                skipped_target,
            )
        self._log_load_complete(len(records))
        logger.info(
            "OGB %s split: train=%d valid=%d test=%d (n_targets=%d, task_type=%s)",
            self.short_name,
            sum(1 for r in records if r.metadata["split_tag"] == "train"),
            sum(1 for r in records if r.metadata["split_tag"] == "valid"),
            sum(1 for r in records if r.metadata["split_tag"] == "test"),
            len(target_cols),
            self.task_type,
        )

        return MoleculeDataset(records)
