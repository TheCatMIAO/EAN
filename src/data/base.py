"""
Base classes for the data module.

Provides abstract base classes for datasets and loaders, following the
project's pattern of extensible components.
"""
import os
import logging
from abc import ABC, abstractmethod
from typing import List, Any, Union, TYPE_CHECKING
import numpy as np

# Attempt to import PyTorch Dataset
try:
    from torch.utils.data import Dataset as TorchDataset
except ImportError:
    class TorchDataset:
        """Fallback if PyTorch is not installed"""
        ...  # Minimal stub

# Use TYPE_CHECKING to avoid circular import at runtime
if TYPE_CHECKING:
    from src.data.structures import DataRecord

logger = logging.getLogger(__name__)


class BaseDataset(TorchDataset, ABC):
    """
    Abstract base class for all dataset types.

    Provides common PyTorch Dataset interface and data accessors.
    Subclasses must implement feature extraction logic.

    Similar pattern to:
    - BaseFeaturizer (concrete methods + _featurize_one hook)
    - BaseModel (abstract interface)
    """

    def __init__(self, records: List[Any]):
        """
        Initialize dataset with a list of records.

        Args:
            records: List of DataRecord objects
        """
        if not isinstance(records, list):
            raise TypeError(f"records must be a list, got {type(records)}")

        self.records = records
        logger.debug(f"Created {self.__class__.__name__} with {len(self.records)} records")

    # --- PyTorch Dataset Interface ---

    def __len__(self) -> int:
        """Return number of records in dataset"""
        return len(self.records)

    def __getitem__(self, idx: Union[int, slice]) -> Any:
        """
        Get record(s) by index or slice.

        Args:
            idx: Integer index or slice object

        Returns:
            Single DataRecord if idx is int, or new dataset instance if slice
        """
        if isinstance(idx, slice):
            # Return new dataset of same type with subset
            return self.__class__(self.records[idx])
        return self.records[idx]

    # --- Data Accessors ---

    @abstractmethod
    def get_features(self) -> Any:
        """
        Get features for all records.

        Must be implemented by subclasses to handle different feature types:
        - Numpy arrays (fingerprints)
        - PyG Data objects (graphs)
        - Other custom representations

        Returns:
            Features in appropriate format for the model type
        """
        pass

    def get_targets(self) -> np.ndarray:
        """
        Get targets for all records.

        Returns:
            Numpy array of targets (may contain None for inference mode)
        """
        if not self.records:
            return np.array([])

        targets = [r.target for r in self.records]
        return np.array(targets)

    def get_ids(self) -> List[str]:
        """Get all molecule IDs"""
        return [r.mol_id for r in self.records]

    def get_smiles(self) -> List[str]:
        """Get all SMILES strings"""
        return [r.smiles for r in self.records]

    # --- Dataset Operations ---

    @abstractmethod
    def subset(self, indices: List[int]) -> 'BaseDataset':
        """
        Create a subset dataset using specified indices.

        Args:
            indices: List of integer indices

        Returns:
            New dataset instance of the same type
        """
        pass

    def __add__(self, other: 'BaseDataset') -> 'BaseDataset':
        """
        Concatenate two datasets.

        Args:
            other: Another dataset of compatible type

        Returns:
            New dataset containing records from both datasets

        Raises:
            TypeError: If other is not a BaseDataset
        """
        if not isinstance(other, BaseDataset):
            return NotImplemented

        # Create instance of the left operand's type
        return self.__class__(self.records + other.records)

    def __repr__(self) -> str:
        """String representation"""
        return f"<{self.__class__.__name__} num_records={len(self.records)}>"


class BaseLoader(ABC):
    """
    Abstract base class for data loaders.

    Provides common functionality for loading data from various sources
    (CSV, SDF, JSON, etc.) and creating dataset instances.

    Similar pattern to BaseSplitter (validation + abstract method).
    """

    def __init__(self, path: str, inference_mode: bool = False):
        """
        Initialize loader.

        Args:
            path: Path to data file or directory
            inference_mode: If True, targets may be None (for prediction)
        """
        self.path = path
        self.inference_mode = inference_mode
        self._validate_path()

    def _validate_path(self) -> None:
        """
        Validate that the data path exists.

        Raises:
            FileNotFoundError: If path does not exist
        """
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"Dataset path not found: {self.path}\n"
                f"Current working directory: {os.getcwd()}"
            )

    @abstractmethod
    def load(self) -> BaseDataset:
        """
        Load data from the source path.

        Must be implemented by subclasses to handle specific file formats.

        Returns:
            Dataset instance populated with loaded records
        """
        pass

    def _log_load_start(self) -> None:
        """Log the start of loading process"""
        logger.info(f"Loading data with {self.__class__.__name__} from {self.path}...")

    def _log_load_complete(self, num_records: int) -> None:
        """Log successful completion"""
        logger.info(
            f"Successfully loaded {num_records} records "
            f"using {self.__class__.__name__}"
        )
