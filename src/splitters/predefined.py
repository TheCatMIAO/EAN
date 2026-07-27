"""Splitter that reuses a precomputed ``split`` column carried in record metadata.

Useful for benchmarks (e.g. MoleculeACE) that ship a fixed train/test partition
so comparisons against published numbers stay apples-to-apples. A validation
slice can be carved out of the train side via ``frac_valid``.
"""

import random
from typing import List, Tuple

from src.data.structures import DataRecord
from src.splitters.base import BaseSplitter, SPLITTERS


@SPLITTERS.register("PredefinedSplitter")
class PredefinedSplitter(BaseSplitter):
    """Split records by a metadata column (default ``split``).

    Recognised tags: ``train`` / ``valid`` (or ``val``) / ``test``. If no
    ``valid`` rows exist in the source data and ``frac_valid`` > 0, a random
    fraction of the train rows is carved out as the validation set.
    """

    def __init__(
        self,
        frac_train: float = 1.0,
        frac_valid: float = 0.0,
        frac_test: float = 0.0,
        seed: int = 42,
        split_column: str = "split",
        artifact=None,
    ):
        # Skip the BaseSplitter fraction-sum check: with a predefined split the
        # train/test ratio is decided by the data, not by these fractions. We
        # only honour ``frac_valid`` to carve a validation slice from train.
        self.frac_train = frac_train
        self.frac_valid = frac_valid
        self.frac_test = frac_test
        self.seed = seed
        self.artifact = artifact
        self.split_column = split_column

    def split(
        self, dataset: List[DataRecord]
    ) -> Tuple[List[DataRecord], List[DataRecord], List[DataRecord]]:
        train, valid, test = [], [], []
        missing = 0
        for record in dataset:
            tag = (record.metadata or {}).get(self.split_column)
            if tag is None:
                missing += 1
                train.append(record)
                continue
            tag = str(tag).strip().lower()
            if tag == "train":
                train.append(record)
            elif tag in ("valid", "val"):
                valid.append(record)
            elif tag == "test":
                test.append(record)
            else:
                missing += 1
                train.append(record)

        if missing:
            print(
                f"PredefinedSplitter: {missing} records missing/unknown "
                f"'{self.split_column}' tag — treated as train."
            )

        if not valid and self.frac_valid > 0:
            rng = random.Random(self.seed)
            indices = list(range(len(train)))
            rng.shuffle(indices)
            n_valid = int(round(len(train) * self.frac_valid))
            valid_idx = set(indices[:n_valid])
            new_train = [r for i, r in enumerate(train) if i not in valid_idx]
            valid = [train[i] for i in sorted(valid_idx)]
            train = new_train

        print(
            f"PredefinedSplitter: Total={len(dataset)} -> "
            f"Train={len(train)}, Valid={len(valid)}, Test={len(test)}"
        )
        return train, valid, test
