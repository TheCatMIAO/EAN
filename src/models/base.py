# src/models/base.py

import os
from abc import ABC, abstractmethod
from typing import List, Optional, Any, Union
import numpy as np


from src.core.registry import MODELS
from src.data.structures import DataRecord


class BaseModel(ABC):




    def __init__(self, **kwargs):
        self.kwargs = kwargs

    @abstractmethod
    def fit(self, train_data: List[DataRecord], valid_data: List[DataRecord] = None) -> None:





        pass

    @abstractmethod
    def predict(self, dataset: List[DataRecord]) -> Any:





        pass

    def predict_proba(self, dataset: List[DataRecord]) -> Any:




        raise NotImplementedError("This model does not support predict_proba.")

    @abstractmethod
    def save(self, path: str) -> None:

        pass

    @abstractmethod
    def load(self, path: str) -> None:

        pass
