"""
PDV (Physicochemical Descriptor Vector) Featurizer

Computes a fixed-width physicochemical descriptor vector from SMILES with:
1. SMILES standardization (desalination, solvent removal)
2. Curated RDKit descriptors and zero padding to the historical input width
3. Outlier handling (±3σ clipping)
4. MinMax normalization [0,1]
5. Training/inference mode support
"""

import json
import logging
import numpy as np
from typing import List, Optional, Tuple, Callable
from datetime import datetime

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Descriptors3D, rdMolDescriptors, GraphDescriptors, EState
except ImportError:
    raise ImportError("RDKit is required for PDV features. Install via 'conda install rdkit'.")

from src.core.registry import FEATURIZERS
from src.features.base import BaseFeaturizer
from src.data.structures import DataRecord

logger = logging.getLogger(__name__)


@FEATURIZERS.register("PDV")
class PDVFeaturizer(BaseFeaturizer):
    """
    Physicochemical Descriptor Vector (PDV) Featurizer

    Computes a fixed-width physicochemical descriptor vector from SMILES with
    normalization. Trailing zero-padding dimensions preserve the input width
    used by the reported experiments.

    Parameters:
        normalize: bool = True              # Whether to apply MinMax normalization
        outlier_sigma: float = 3.0          # Standard deviation threshold for outlier clipping
        norm_stats_path: Optional[str]      # Path to save/load normalization stats
        auto_fit: bool = True               # Automatically fit on first call
        descriptor_subset: Optional[List[str]] = None  # Use specific descriptors only
        exclude_3d: bool = False            # Exclude 3D descriptors (PMI, NPR, etc.)

    Usage:
        # Training mode (auto fit)
        featurizer = PDVFeaturizer(auto_fit=True, norm_stats_path='pdv_stats.json')
        train_records = featurizer(train_records)

        # Inference mode (load stats)
        featurizer = PDVFeaturizer(auto_fit=False)
        featurizer.load_norm_stats('pdv_stats.json')
        test_records = featurizer(test_records)

        # Exclude 3D descriptors (for SMILES without conformers)
        featurizer = PDVFeaturizer(exclude_3d=True)
        records = featurizer(records)
    """

    def __init__(
        self,
        normalize: bool = True,
        outlier_sigma: float = 3.0,
        norm_stats_path: Optional[str] = None,
        auto_fit: bool = True,
        descriptor_subset: Optional[List[str]] = None,
        exclude_3d: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.normalize = normalize
        self.outlier_sigma = outlier_sigma
        self.norm_stats_path = norm_stats_path
        self.auto_fit = auto_fit
        self.descriptor_subset = descriptor_subset
        self.exclude_3d = exclude_3d

        # 3D descriptors that require conformers
        self._3d_descriptors = {'PMI1', 'PMI2', 'PMI3', 'NPR1', 'NPR2',
                               'Asphericity', 'SpherocityIndex',
                               'RadiusOfGyration', 'InertialShapeFactor',
                               'Eccentricity'}

        # Get descriptor list and functions
        self.descriptor_names = self._get_descriptor_list()
        if descriptor_subset:
            self.descriptor_names = descriptor_subset
        elif exclude_3d:
            # Filter out 3D descriptors
            self.descriptor_names = [d for d in self.descriptor_names
                                    if d not in self._3d_descriptors]

        self.descriptor_funcs = self._build_descriptor_functions()

        # Normalization statistics
        self.norm_stats = {
            'min': np.zeros(len(self.descriptor_names)),
            'max': np.ones(len(self.descriptor_names)),
            'mean': np.zeros(len(self.descriptor_names)),
            'std': np.ones(len(self.descriptor_names)),
            'fitted': False,
            'n_samples': 0
        }
        self.is_fitted = False

        # Track whether we've warned about 3D descriptors
        self._3d_warning_shown = False

    @staticmethod
    def standardize_smiles(smiles: str) -> str:









        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""

        # Get fragments and keep largest
        frags = Chem.GetMolFrags(mol, asMols=True)
        if not frags:
            return ""

        largest_frag = max(frags, key=lambda x: x.GetNumAtoms())
        return Chem.MolToSmiles(largest_frag, canonical=True)

    def _get_descriptor_list(self) -> List[str]:
        """
        Get descriptor and zero-padding dimension names

        Returns:
            List of feature names
        """
        base_descriptors = [
            'MolWt', 'HeavyAtomMolWt', 'ExactMolWt', 'NumValenceElectrons',
            'NumHeavyAtoms', 'FractionCSP3', 'TPSA', 'LabuteASA',
            'MolLogP', 'MolMR', 'BalabanJ', 'BertzCT', 'Chi0', 'Chi0n',
            'Chi0v', 'Chi1', 'Chi1n', 'Chi1v', 'Chi2n', 'Chi2v',
            'Chi3n', 'Chi3v', 'Chi4n', 'Chi4v', 'HallKierAlpha',
            'Kappa1', 'Kappa2', 'Kappa3', 'AvgIpc',
            'NumHDonors', 'NumHAcceptors', 'NumHeteroatoms',
            'NumRotatableBonds', 'NumAromaticRings', 'NumSaturatedRings',
            'NumAliphaticRings', 'NumAromaticHeterocycles',
            'NumSaturatedHeterocycles', 'NumAliphaticHeterocycles',
            'RingCount', 'FpDensityMorgan1', 'FpDensityMorgan2',
            'FpDensityMorgan3', 'MaxPartialCharge', 'MinPartialCharge',
            'MaxAbsPartialCharge', 'MinAbsPartialCharge', 'qed',
            'MolFormula', 'NumAtoms', 'NumChiralCenters', 'NumUnspecifiedChiralCenters',
            'FluorineCount', 'ChlorineCount', 'BromineCount', 'IodineCount',
            'NitrogenCount', 'OxygenCount', 'SulfurCount', 'PhosphorusCount',
            'CarbonCount', 'HydrogenCount', 'HeavyAtomCount', 'IsotopeAtomCount',
            'NumRadicalElectrons', 'NumAromaticCarbocycles',
            'NumSaturatedCarbocycles', 'NumAliphaticCarbocycles',
            'NumLipinskiHBA', 'NumLipinskiHBD', 'NumAmideBonds', 'NumBridgeheadAtoms',
            'NumHeterocycles', 'NumSpiroAtoms', 'NumAtomStereoCenters',
            'NumUnspecifiedAtomStereoCenters', 'NumBondStereoCenters',
            'NumUnspecifiedBondStereoCenters',
        ]

        extended_descriptors = [
            'PEOE_VSA1', 'PEOE_VSA2', 'PEOE_VSA3', 'PEOE_VSA4', 'PEOE_VSA5',
            'PEOE_VSA6', 'PEOE_VSA7', 'PEOE_VSA8', 'PEOE_VSA9', 'PEOE_VSA10',
            'PEOE_VSA11', 'PEOE_VSA12', 'PEOE_VSA13', 'PEOE_VSA14',
            'SMR_VSA1', 'SMR_VSA2', 'SMR_VSA3', 'SMR_VSA4', 'SMR_VSA5',
            'SMR_VSA6', 'SMR_VSA7', 'SMR_VSA8', 'SMR_VSA9', 'SMR_VSA10',
            'SlogP_VSA1', 'SlogP_VSA2', 'SlogP_VSA3', 'SlogP_VSA4', 'SlogP_VSA5',
            'SlogP_VSA6', 'SlogP_VSA7', 'SlogP_VSA8', 'SlogP_VSA9', 'SlogP_VSA10',
            'SlogP_VSA11', 'SlogP_VSA12', 'EState_VSA1', 'EState_VSA2',
            'EState_VSA3', 'EState_VSA4', 'EState_VSA5', 'EState_VSA6',
            'EState_VSA7', 'EState_VSA8', 'EState_VSA9', 'EState_VSA10',
            'EState_VSA11', 'EState_VSA12', 'EState_VSA13', 'EState_VSA14',
            'VSA_EState1', 'VSA_EState2', 'VSA_EState3', 'VSA_EState4',
            'VSA_EState5', 'VSA_EState6', 'VSA_EState7', 'VSA_EState8',
            'VSA_EState9', 'VSA_EState10', 'VSA_EState11', 'VSA_EState12',
            'MaxEStateIndex', 'MinEStateIndex',
            'MaxAbsEStateIndex', 'MinAbsEStateIndex', 'Ipc', 'PMI1', 'PMI2',
            'PMI3', 'RadiusOfGyration', 'InertialShapeFactor', 'Eccentricity',
            'Asphericity', 'SpherocityIndex', 'NPR1', 'NPR2',
        ]

        # Combine and deduplicate the computed descriptors.
        all_descriptors = list(dict.fromkeys(base_descriptors + extended_descriptors))

        # Preserve the fixed input width used by the reported experiments.
        if len(all_descriptors) > 200:
            all_descriptors = all_descriptors[:200]
        # Unused trailing dimensions are deterministic zeros.
        while len(all_descriptors) < 200:
            all_descriptors.append(f"PaddingDimension_{len(all_descriptors)}")

        return all_descriptors

    def _build_descriptor_functions(self) -> List[Tuple[str, Callable]]:
        """
        Build list of (name, function) tuples for all descriptors

        Returns:
            List of (descriptor_name, descriptor_function) tuples
        """
        func_map = {
            # Molecular weight & size
            'MolWt': Descriptors.MolWt,
            'HeavyAtomMolWt': Descriptors.HeavyAtomMolWt,
            'ExactMolWt': Descriptors.ExactMolWt,
            'NumValenceElectrons': Descriptors.NumValenceElectrons,

            # Lipinski and counts
            'NumHDonors': Descriptors.NumHDonors,
            'NumHAcceptors': Descriptors.NumHAcceptors,
            'NumLipinskiHBA': Descriptors.NumHAcceptors,
            'NumLipinskiHBD': Descriptors.NumHDonors,
            'NumHeteroatoms': Descriptors.NumHeteroatoms,
            'NumRotatableBonds': Descriptors.NumRotatableBonds,
            'NumHeavyAtoms': Descriptors.HeavyAtomCount,
            'HeavyAtomCount': Descriptors.HeavyAtomCount,

            # Surface area
            'TPSA': Descriptors.TPSA,
            'LabuteASA': Descriptors.LabuteASA,

            # LogP and MR
            'MolLogP': Descriptors.MolLogP,
            'MolMR': Descriptors.MolMR,

            # Connectivity indices
            'Chi0': Descriptors.Chi0,
            'Chi0n': Descriptors.Chi0n,
            'Chi0v': Descriptors.Chi0v,
            'Chi1': Descriptors.Chi1,
            'Chi1n': Descriptors.Chi1n,
            'Chi1v': Descriptors.Chi1v,
            'Chi2n': Descriptors.Chi2n,
            'Chi2v': Descriptors.Chi2v,
            'Chi3n': Descriptors.Chi3n,
            'Chi3v': Descriptors.Chi3v,
            'Chi4n': Descriptors.Chi4n,
            'Chi4v': Descriptors.Chi4v,

            # Kappa shape indices
            'Kappa1': Descriptors.Kappa1,
            'Kappa2': Descriptors.Kappa2,
            'Kappa3': Descriptors.Kappa3,

            # Other indices
            'BalabanJ': Descriptors.BalabanJ,
            'BertzCT': Descriptors.BertzCT,
            'HallKierAlpha': Descriptors.HallKierAlpha,
            'AvgIpc': lambda m: GraphDescriptors.Ipc(m, avg=True),

            # Ring counts
            'RingCount': Descriptors.RingCount,
            'NumAromaticRings': Descriptors.NumAromaticRings,
            'NumSaturatedRings': Descriptors.NumSaturatedRings,
            'NumAliphaticRings': Descriptors.NumAliphaticRings,
            'NumAromaticHeterocycles': Descriptors.NumAromaticHeterocycles,
            'NumSaturatedHeterocycles': Descriptors.NumSaturatedHeterocycles,
            'NumAliphaticHeterocycles': Descriptors.NumAliphaticHeterocycles,
            'NumAromaticCarbocycles': Descriptors.NumAromaticCarbocycles,
            'NumSaturatedCarbocycles': Descriptors.NumSaturatedCarbocycles,
            'NumAliphaticCarbocycles': Descriptors.NumAliphaticCarbocycles,
            'NumHeterocycles': lambda m: (
                Descriptors.NumAromaticHeterocycles(m) + Descriptors.NumSaturatedHeterocycles(m)
            ),

            # Fraction SP3
            'FractionCSP3': Descriptors.FractionCSP3,

            # Fingerprint density
            'FpDensityMorgan1': lambda m: rdMolDescriptors.CalcFpDensity(m, radius=1),
            'FpDensityMorgan2': lambda m: rdMolDescriptors.CalcFpDensity(m, radius=2),
            'FpDensityMorgan3': lambda m: rdMolDescriptors.CalcFpDensity(m, radius=3),

            # Partial charges
            'MaxPartialCharge': Descriptors.MaxPartialCharge,
            'MinPartialCharge': Descriptors.MinPartialCharge,
            'MaxAbsPartialCharge': Descriptors.MaxAbsPartialCharge,
            'MinAbsPartialCharge': Descriptors.MinAbsPartialCharge,

            # QED
            'qed': Descriptors.qed,

            # Stereo centers
            'NumChiralCenters': lambda m: len(Chem.FindMolChiralCenters(m, includeUnassigned=False)),
            'NumUnspecifiedChiralCenters': lambda m: len([c for c in Chem.FindMolChiralCenters(m, includeUnassigned=True) if c[1] == '?']),
            'NumAtomStereoCenters': lambda m: len(Chem.FindMolChiralCenters(m, includeUnassigned=True)),
            'NumUnspecifiedAtomStereoCenters': lambda m: len([c for c in Chem.FindMolChiralCenters(m, includeUnassigned=True) if c[1] == '?']),
            'NumBondStereoCenters': lambda m: sum(1 for bond in m.GetBonds() if bond.GetStereo() != Chem.BondStereo.STEREONONE),
            'NumUnspecifiedBondStereoCenters': lambda m: sum(1 for bond in m.GetBonds() if bond.GetStereo() == Chem.BondStereo.STEREOANY),

            # Element counts
            'CarbonCount': lambda m: self._count_element(m, 6),
            'NitrogenCount': lambda m: self._count_element(m, 7),
            'OxygenCount': lambda m: self._count_element(m, 8),
            'SulfurCount': lambda m: self._count_element(m, 16),
            'PhosphorusCount': lambda m: self._count_element(m, 15),
            'FluorineCount': lambda m: self._count_element(m, 9),
            'ChlorineCount': lambda m: self._count_element(m, 17),
            'BromineCount': lambda m: self._count_element(m, 35),
            'IodineCount': lambda m: self._count_element(m, 53),
            'HydrogenCount': lambda m: sum(1 for atom in m.GetAtoms() if atom.GetAtomicNum() == 1),

            # Other counts
            'NumAtoms': lambda m: m.GetNumAtoms(),
            'IsotopeAtomCount': lambda m: sum(1 for atom in m.GetAtoms() if atom.GetIsotope() != 0),
            'NumRadicalElectrons': Descriptors.NumRadicalElectrons,
            'NumAmideBonds': getattr(Descriptors, 'NumAmideBonds', rdMolDescriptors.CalcNumAmideBonds),
            'NumBridgeheadAtoms': rdMolDescriptors.CalcNumBridgeheadAtoms,
            'NumSpiroAtoms': rdMolDescriptors.CalcNumSpiroAtoms,

            # EState indices
            'MaxEStateIndex': Descriptors.MaxEStateIndex,
            'MinEStateIndex': Descriptors.MinEStateIndex,
            'MaxAbsEStateIndex': Descriptors.MaxAbsEStateIndex,
            'MinAbsEStateIndex': Descriptors.MinAbsEStateIndex,

            # 3D descriptors (may require conformer)
            'Ipc': GraphDescriptors.Ipc,
            'PMI1': Descriptors3D.PMI1,
            'PMI2': Descriptors3D.PMI2,
            'PMI3': Descriptors3D.PMI3,
            'RadiusOfGyration': Descriptors3D.RadiusOfGyration,
            'InertialShapeFactor': Descriptors3D.InertialShapeFactor,
            'Eccentricity': Descriptors3D.Eccentricity,
            'Asphericity': Descriptors3D.Asphericity,
            'SpherocityIndex': Descriptors3D.SpherocityIndex,
            'NPR1': Descriptors3D.NPR1,
            'NPR2': Descriptors3D.NPR2,
        }

        # Build descriptor list
        descriptor_funcs = []
        for desc_name in self.descriptor_names:
            if desc_name in func_map:
                descriptor_funcs.append((desc_name, func_map[desc_name]))
            elif desc_name.startswith('PEOE_VSA'):
                idx = int(desc_name.split('PEOE_VSA')[1])
                descriptor_funcs.append((desc_name, lambda m, i=idx: self._get_vsa_descriptor(m, 'PEOE_VSA', i)))
            elif desc_name.startswith('SMR_VSA'):
                idx = int(desc_name.split('SMR_VSA')[1])
                descriptor_funcs.append((desc_name, lambda m, i=idx: self._get_vsa_descriptor(m, 'SMR_VSA', i)))
            elif desc_name.startswith('SlogP_VSA'):
                idx = int(desc_name.split('SlogP_VSA')[1])
                descriptor_funcs.append((desc_name, lambda m, i=idx: self._get_vsa_descriptor(m, 'SlogP_VSA', i)))
            elif desc_name.startswith('EState_VSA'):
                idx = int(desc_name.split('EState_VSA')[1])
                descriptor_funcs.append((desc_name, lambda m, i=idx: self._get_vsa_descriptor(m, 'EState_VSA', i)))
            elif desc_name.startswith('VSA_EState'):
                idx = int(desc_name.split('VSA_EState')[1])
                descriptor_funcs.append((desc_name, lambda m, i=idx: self._get_vsa_descriptor(m, 'VSA_EState', i)))
            elif desc_name == 'MolFormula':
                descriptor_funcs.append((desc_name, lambda m: len(Chem.CalcMolFormula(m))))
            else:
                # Historical zero-padding dimension.
                descriptor_funcs.append((desc_name, lambda m: 0.0))

        return descriptor_funcs

    def _count_element(self, mol: Chem.Mol, atomic_num: int) -> int:
        """Count atoms with specific atomic number"""
        return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == atomic_num)

    def _get_vsa_descriptor(self, mol: Chem.Mol, vtype: str, idx: int) -> float:
        """
        Get VSA descriptor value by type and index

        Args:
            mol: RDKit molecule object
            vtype: VSA descriptor type ('PEOE_VSA', 'SMR_VSA', 'SlogP_VSA', 'EState_VSA', 'VSA_EState')
            idx: Descriptor index (1-based)

        Returns:
            Descriptor value
        """
        try:
            if vtype == 'PEOE_VSA':
                vals = rdMolDescriptors.PEOE_VSA_(mol)
            elif vtype == 'SMR_VSA':
                vals = rdMolDescriptors.SMR_VSA_(mol)
            elif vtype == 'SlogP_VSA':
                vals = rdMolDescriptors.SlogP_VSA_(mol)
            elif vtype == 'EState_VSA':
                vals = rdMolDescriptors.EState_VSA_(mol)
            elif vtype == 'VSA_EState':
                vals = rdMolDescriptors.VSA_EState_(mol)
            else:
                return 0.0

            if idx - 1 < len(vals):
                return float(vals[idx - 1])
            return 0.0
        except Exception:
            return 0.0

    def _compute_raw_descriptors(self, mol: Chem.Mol) -> np.ndarray:
        """
        Compute all descriptors for a single molecule

        Args:
            mol: RDKit molecule object

        Returns:
            np.ndarray of shape (n_descriptors,) with raw descriptor values
        """
        # Check if molecule has 3D conformer
        has_conformer = mol.GetNumConformers() > 0

        # One-time warning: if lacking 3D conformer and dataset contains 3D descriptors
        if not has_conformer and not self._3d_warning_shown:
            has_3d = any(name in self.descriptor_names for name in self._3d_descriptors)
            if has_3d:
                logger.warning(
                    "⚠️ 3D descriptors detected but molecule has no conformers. "
                    "These descriptors will be skipped and set to NaN. "
                    "Consider generating 3D conformers or removing 3D descriptors."
                )
                self._3d_warning_shown = True

        values = []
        for desc_name, desc_func in self.descriptor_funcs:
            try:
                # Skip 3D descriptors if no conformer available
                if desc_name in self._3d_descriptors:
                    if not has_conformer:
                        values.append(np.nan)
                        continue

                val = desc_func(mol)

                # Handle edge cases
                if val is None:
                    val = np.nan
                else:
                    val = float(val)

                    # Check for invalid values
                    if np.isnan(val) or np.isinf(val):
                        val = np.nan

                values.append(val)

            except Exception as e:
                logger.debug(f"Descriptor {desc_name} failed: {e}")
                values.append(np.nan)

        return np.array(values, dtype=np.float32)

    def _handle_outliers(
        self,
        features: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray
    ) -> np.ndarray:
        """
        Replace NaN with 0, clip outliers to ±3σ

        Args:
            features: Raw descriptor array (n_samples, n_descriptors)
            mean: Mean values for each descriptor
            std: Standard deviation for each descriptor

        Returns:
            Cleaned feature array
        """
        # Replace NaN with 0
        cleaned = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        # Clip outliers to ±3σ
        lower_bound = mean - self.outlier_sigma * std
        upper_bound = mean + self.outlier_sigma * std

        cleaned = np.clip(cleaned, lower_bound, upper_bound)

        return cleaned

    def fit(self, records: List[DataRecord]) -> 'PDVFeaturizer':
        """
        Compute normalization statistics from training data only

        Args:
            records: List of DataRecord objects (must have features already computed)

        Returns:
            self (for method chaining)
        """
        logger.info("Fitting PDV normalization statistics...")

        # Collect all features
        all_features = []
        for record in records:
            if record.features is not None:
                all_features.append(record.features)

        if not all_features:
            raise ValueError("No valid features found for fitting")

        X = np.vstack(all_features)  # (n_samples, n_descriptors)

        # Compute statistics per descriptor
        self.norm_stats['min'] = np.min(X, axis=0)
        self.norm_stats['max'] = np.max(X, axis=0)
        self.norm_stats['mean'] = np.mean(X, axis=0)
        self.norm_stats['std'] = np.std(X, axis=0)
        self.norm_stats['fitted'] = True
        self.norm_stats['n_samples'] = len(X)

        # Handle constant descriptors (max == min)
        constant_mask = self.norm_stats['max'] == self.norm_stats['min']
        if np.any(constant_mask):
            logger.warning(f"Found {np.sum(constant_mask)} constant descriptors")
            # Set range to 1 to avoid division by zero
            self.norm_stats['max'][constant_mask] = self.norm_stats['min'][constant_mask] + 1.0

        self.is_fitted = True
        logger.info(f"Fitted on {len(X)} samples with {X.shape[1]} descriptors")

        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        """
        Apply normalization using fitted statistics

        Args:
            features: Raw features (n_samples, n_descriptors)

        Returns:
            Normalized features in [0, 1]
        """
        if not self.is_fitted:
            raise RuntimeError("PDVFeaturizer not fitted. Call fit() first.")

        if not self.normalize:
            return features

        # MinMax normalization
        min_val = self.norm_stats['min']
        max_val = self.norm_stats['max']
        range_val = max_val - min_val

        normalized = (features - min_val) / range_val

        # Clip to [0, 1] to handle floating point errors
        normalized = np.clip(normalized, 0.0, 1.0)

        return normalized

    def save_norm_stats(self, path: str):
        """
        Save normalization statistics to JSON

        Args:
            path: File path (e.g., 'pdv_norm_stats.json')
        """
        stats = {
            'min': self.norm_stats['min'].tolist(),
            'max': self.norm_stats['max'].tolist(),
            'mean': self.norm_stats['mean'].tolist(),
            'std': self.norm_stats['std'].tolist(),
            'fitted': self.norm_stats['fitted'],
            'n_samples': self.norm_stats['n_samples'],
            'descriptor_names': self.descriptor_names,
            'outlier_sigma': self.outlier_sigma,
            'normalize': self.normalize,
            'timestamp': datetime.now().isoformat()
        }

        with open(path, 'w') as f:
            json.dump(stats, f, indent=2)

        logger.info(f"Saved normalization stats to {path}")

    def load_norm_stats(self, path: str):
        """
        Load normalization statistics from JSON

        Args:
            path: File path to saved stats
        """
        with open(path, 'r') as f:
            stats = json.load(f)

        # Restore arrays
        for key in ['min', 'max', 'mean', 'std']:
            self.norm_stats[key] = np.array(stats[key])

        self.norm_stats['fitted'] = stats['fitted']
        self.norm_stats['n_samples'] = stats['n_samples']

        # Restore descriptor names if provided
        if 'descriptor_names' in stats:
            self.descriptor_names = stats['descriptor_names']

        self.is_fitted = True
        logger.info(f"Loaded normalization stats from {path} (n={stats['n_samples']})")

    def _featurize_one(self, smiles: str) -> Optional[np.ndarray]:
        """
        Featurize a single SMILES string

        Note: This returns raw (unnormalized) descriptors.
        Normalization is applied later based on mode.

        Args:
            smiles: SMILES string

        Returns:
            Raw descriptor vector or None if failed
        """
        # Step 1: Standardize SMILES
        std_smiles = self.standardize_smiles(smiles)
        if not std_smiles:
            logger.warning(f"SMILES standardization failed: {smiles}")
            return None

        # Step 2: Parse molecule
        mol = Chem.MolFromSmiles(std_smiles)
        if mol is None:
            logger.warning(f"Failed to parse standardized SMILES: {std_smiles}")
            return None

        # Step 3: Compute raw descriptors
        raw_features = self._compute_raw_descriptors(mol)

        # Step 4: Apply basic cleaning (NaN -> 0, inf -> 0)
        cleaned_features = np.nan_to_num(raw_features, nan=0.0, posinf=0.0, neginf=0.0)

        return cleaned_features

    def __call__(self, records: List[DataRecord]) -> List[DataRecord]:
        """
        Override parent to support fit-transform pattern

        This method handles two modes:
        1. Training mode: fit(featurized_data) -> transform()
        2. Inference mode: transform() using stored statistics

        Args:
            records: List of DataRecord objects

        Returns:
            List of DataRecord objects with features
        """
        logger.info(f"Running PDVFeaturizer on {len(records)} records...")

        valid_records = []
        raw_features_list = []

        # Step 1: Featurize all records (raw, unnormalized)
        for record in records:
            try:
                feat = self._featurize_one(record.smiles)
                if feat is not None:
                    raw_features_list.append(feat)
                    # Temporarily store raw features
                    record.features = feat
                    valid_records.append(record)
            except Exception as e:
                logger.warning(f"Failed to featurize {record.smiles}: {e}")

        if not valid_records:
            logger.error("No valid records after featurization")
            return valid_records

        # Stack raw features
        raw_features = np.vstack(raw_features_list)  # (n_valid, n_descriptors)

        # Step 2: Handle mode
        if self.auto_fit and not self.is_fitted:
            # TRAINING MODE: Fit on this data
            logger.info("Training mode: fitting normalization statistics...")
            self.fit(valid_records)

            # Apply outlier handling using training stats
            mean = self.norm_stats['mean']
            std = self.norm_stats['std']
            cleaned = self._handle_outliers(raw_features, mean, std)

            # Apply normalization
            normalized = self.transform(cleaned)

            # Update records with normalized features
            for i, record in enumerate(valid_records):
                record.features = normalized[i]

        else:
            # INFERENCE MODE: Use existing statistics
            if not self.is_fitted:
                raise RuntimeError("PDVFeaturizer in inference mode but not fitted. "
                                 "Load normalization stats or set auto_fit=True")

            logger.info("Inference mode: using stored normalization statistics...")

            # Apply outlier handling using stored stats
            mean = self.norm_stats['mean']
            std = self.norm_stats['std']
            cleaned = self._handle_outliers(raw_features, mean, std)

            # Apply normalization
            normalized = self.transform(cleaned)

            # Update records
            for i, record in enumerate(valid_records):
                record.features = normalized[i]

        # Step 3: Save statistics if path provided
        if self.norm_stats_path and self.is_fitted:
            self.save_norm_stats(self.norm_stats_path)

        logger.info(f"Featurization complete. {len(valid_records)}/{len(records)} succeeded.")
        return valid_records
