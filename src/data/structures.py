import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from src.data.base import BaseDataset


try:
    from torch.utils.data import Dataset
except ImportError:

    class Dataset:
        ...


@dataclass
class DataRecord:




    smiles: str


    mol_id: str



    target: Optional[Union[float, int, List[float], np.ndarray]] = None


    target_raw: Optional[Union[float, int, List[float], np.ndarray]] = None



    features: Any = None



    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self):

        feat_info = type(self.features).__name__ if self.features is not None else "None"
        return f"<DataRecord id={self.mol_id}, smiles={self.smiles[:15]}..., target={self.target}, feat={feat_info}>"


class MoleculeDataset(BaseDataset):












    def get_features(self):













        if not self.records:
            return np.array([])


        first_feat = self.records[0].features
        if first_feat is None:
            raise ValueError("Features have not been generated yet. Run a Featurizer first.")



        if isinstance(first_feat, (np.ndarray, list)):
            return np.stack([r.features for r in self.records])
        else:

            return [r.features for r in self.records]

    def subset(self, indices: List[int]):









        subset_records = [self.records[i] for i in indices]
        return MoleculeDataset(subset_records)
