import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdmolops
from torch_geometric.data import Data

from src.core.registry import FEATURIZERS
from src.features.base import BaseFeaturizer
from src.data.structures import DataRecord



def one_hot_encoding(value, choices):




    encoding = [0] * (len(choices) + 1)
    index = choices.index(value) if value in choices else -1
    encoding[index] = 1
    return encoding



ATOM_Features = {
    'atomic_num': [5, 6, 7, 8, 9, 15, 16, 17, 35, 53],  # B, C, N, O, F, P, S, Cl, Br, I
    'degree': [0, 1, 2, 3, 4, 5],
    'formal_charge': [-1, -2, 1, 2, 0],
    'chirality': ['CHI_UNSPECIFIED', 'CHI_TETRAHEDRAL_CW', 'CHI_TETRAHEDRAL_CCW'],
    'hybridization': [
        Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2, Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D, Chem.rdchem.HybridizationType.SP3D2
    ],
}




@FEATURIZERS.register("MolGraph")
class MolGraphFeaturizer(BaseFeaturizer):
    def __init__(self, use_edges=True, **kwargs):






        super().__init__(**kwargs)
        self.use_edges = use_edges

    def _get_atom_features(self, atom):

        features = (
            one_hot_encoding(atom.GetAtomicNum(), ATOM_Features['atomic_num']) +
            one_hot_encoding(atom.GetTotalDegree(), ATOM_Features['degree']) +
            one_hot_encoding(atom.GetFormalCharge(), ATOM_Features['formal_charge']) +
            one_hot_encoding(str(atom.GetChiralTag()), ATOM_Features['chirality']) +
            one_hot_encoding(atom.GetHybridization(), ATOM_Features['hybridization']) +
            [1 if atom.GetIsAromatic() else 0] + [atom.GetMass() * 0.01]
        )
        return features

    def _get_bond_features(self, bond):

        bt = bond.GetBondType()
        features = [
            1 if bt == Chem.rdchem.BondType.SINGLE else 0, 1 if bt == Chem.rdchem.BondType.DOUBLE else 0,
            1 if bt == Chem.rdchem.BondType.TRIPLE else 0, 1 if bt == Chem.rdchem.BondType.AROMATIC else 0,
            1 if bond.GetIsConjugated() else 0, 1 if bond.IsInRing() else 0
        ]
        return features

    def _smiles_to_graph(self, smiles):

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None


        atom_features_list = []
        for atom in mol.GetAtoms():
            atom_features_list.append(self._get_atom_features(atom))
        x = torch.tensor(atom_features_list, dtype=torch.float)


        if self.use_edges:
            edges_list = []
            edge_features_list = []

            for bond in mol.GetBonds():
                i = bond.GetBeginAtomIdx()
                j = bond.GetEndAtomIdx()

                edge_feature = self._get_bond_features(bond)


                edges_list.append((i, j))
                edge_features_list.append(edge_feature)

                edges_list.append((j, i))
                edge_features_list.append(edge_feature)

            if len(edges_list) > 0:
                edge_index = torch.tensor(edges_list, dtype=torch.long).t().contiguous()
                edge_attr = torch.tensor(edge_features_list, dtype=torch.float)
            else:

                edge_index = torch.empty((2, 0), dtype=torch.long)
                edge_attr = torch.empty((0, 6), dtype=torch.float)
        else:


            adj = rdmolops.GetAdjacencyMatrix(mol)
            edge_index, _ = torch.from_numpy(adj).nonzero().t().contiguous(), None
            edge_attr = None


        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        return data

    def __call__(self, records):







        import numpy as np

        valid_records = []
        for record in records:
            graph_data = self._smiles_to_graph(record.smiles)
            if graph_data is not None:
                # Single-task: scalar → (1, 1) tensor.
                # Multi-task:  np.ndarray of K → (1, K) tensor (preserves NaN
                # so MaskedBCEWithLogits can mask missing endpoints).
                t = record.target
                if t is None:
                    arr = np.array([[0.0]], dtype=np.float32)
                elif isinstance(t, np.ndarray):
                    arr = np.asarray(t, dtype=np.float32).reshape(1, -1)
                else:
                    arr = np.array([[float(t)]], dtype=np.float32)
                graph_data.y = torch.tensor(arr, dtype=torch.float)

                record.features = graph_data
                valid_records.append(record)
            else:
                print(f"Warning: Failed to featurize {record.smiles}")

        return valid_records
