# src/splitters/base.py

from abc import ABC, abstractmethod
from typing import List, Tuple
import math


from src.data.structures import DataRecord
from src.core.registry import SPLITTERS


class BaseSplitter(ABC):



    def __init__(self,
                 frac_train: float = 0.8,
                 frac_valid: float = 0.0,
                 frac_test: float = 0.2,
                 seed: int = 42,
                 artifact=None):







        self.frac_train = frac_train
        self.frac_valid = frac_valid
        self.frac_test = frac_test
        self.seed = seed
        self.artifact = artifact


        total = frac_train + frac_valid + frac_test
        if not math.isclose(total, 1.0, rel_tol=1e-5):
            raise ValueError(f"Split fractions must sum to 1.0, got {total:.4f}")

    @abstractmethod
    def split(self, dataset: List[DataRecord]) -> Tuple[List[DataRecord], List[DataRecord], List[DataRecord]]:



        pass
