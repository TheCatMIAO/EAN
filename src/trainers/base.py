# src/trainers/base.py


from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any

from src.models.base import BaseModel
from src.data.structures import DataRecord


class BaseTrainer(ABC):




    def __init__(self,
                 model: BaseModel,
                 config: Dict,
                 evaluator: Any = None,
                 task: Any = None,
                 artifact_manager: Any = None):







        self.model = model
        self.config = config
        self.evaluator = evaluator
        self.task = task
        self.artifact = artifact_manager

    @abstractmethod
    def run(self,
            train_data: List[DataRecord],
            valid_data: List[DataRecord] = None,
            test_data: List[DataRecord] = None) -> Dict[str, float]:



        pass

    def run_epoch(self):
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement run_epoch() before it can be called."
        )

    def on_train_end(self):
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement on_train_end() before it can be called."
        )
