from typing import List, Optional, Callable, Any
from tqdm import tqdm
from src.data.structures import DataRecord
import logging
import time
import functools

logger = logging.getLogger(__name__)


# Module-level worker function for multiprocessing (must be pickleable)
def _worker_featurize(featurizer_instance, smiles: str) -> tuple:
    """Worker function for parallel processing (module-level for pickling)"""
    try:
        feat = featurizer_instance._featurize_one(smiles)
        return (smiles, feat, None)
    except Exception as e:
        return (smiles, None, str(e))


def timed_featurization(func: Callable) -> Callable:
    """Decorator to time featurization operations"""
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        start_time = time.time()
        result = func(self, *args, **kwargs)
        elapsed = time.time() - start_time

        n_records = len(args[0]) if args and hasattr(args[0], '__len__') else 0
        throughput = n_records / elapsed if elapsed > 0 and n_records > 0 else 0

        logger.info(
            f"{func.__name__} completed in {elapsed:.2f}s "
            f"({n_records} records, {throughput:.2f} records/sec)"
        )
        return result
    return wrapper


class BaseFeaturizer:

    def __init__(
        self,
        n_jobs: int = 1,
        disable_parallel: bool = False,
        device: str = "cpu",
        batch_size: int = 32,
        use_gpu: bool = False,
        verbose_timing: bool = False
    ):









        self.n_jobs = n_jobs
        self.disable_parallel = disable_parallel
        self.device = device
        self.batch_size = batch_size
        self.use_gpu = use_gpu
        self.verbose_timing = verbose_timing

        if n_jobs == -1:
            import multiprocessing
            self.n_jobs = multiprocessing.cpu_count()

        # Determine actual device to use
        self.device = self._determine_device()

    def _determine_device(self) -> str:

        if not self.use_gpu:
            return "cpu"

        # Check if GPU is available
        try:
            import torch
            if torch.cuda.is_available():
                # Validate the requested device
                if self.device.startswith("cuda"):
                    device_count = torch.cuda.device_count()
                    if device_count > 0:
                        logger.info(f"Using GPU device: {self.device}")
                        return self.device
                    else:
                        logger.warning("Requested CUDA device but no CUDA devices available")
                else:
                    logger.warning(f"Requested device '{self.device}' but use_gpu=True, defaulting to cuda:0")
                    return "cuda:0"
            else:
                logger.warning("GPU requested but CUDA not available, falling back to CPU")
                return "cpu"
        except ImportError:
            logger.warning("PyTorch not available, falling back to CPU")
            return "cpu"

    def _should_use_gpu(self) -> bool:

        return self.use_gpu and self.device.startswith("cuda")

    def _get_actual_batch_size(self) -> int:

        if not self._should_use_gpu():
            return self.batch_size

        try:
            import torch
            if torch.cuda.is_available():
                # Get current GPU memory usage
                device_id = int(self.device.split(":")[1]) if ":" in self.device else 0
                allocated = torch.cuda.memory_allocated(device_id)
                total = torch.cuda.get_device_properties(device_id).total_memory
                usage = allocated / total

                # Reduce batch size if memory usage is high
                if usage > 0.9:
                    new_batch_size = max(32, self.batch_size // 2)
                    logger.warning(
                        f"GPU memory usage high ({usage:.1%}), "
                        f"reducing batch_size from {self.batch_size} to {new_batch_size}"
                    )
                    return new_batch_size

                return self.batch_size
        except Exception as e:
            logger.warning(f"Could not check GPU memory: {e}")

        return self.batch_size

    @timed_featurization
    def __call__(self, records: List[DataRecord]) -> List[DataRecord]:


        if self._should_use_gpu():
            return self._featurize_gpu_mode(records)


        use_parallel = (self.n_jobs > 1 and
                        not self.disable_parallel and
                        len(records) > 10)

        if use_parallel:
            return self._featurize_parallel(records)
        else:
            return self._featurize_sequential(records)

    def _featurize_sequential(self, records: List[DataRecord]) -> List[DataRecord]:

        logger.info(f"Running {self.__class__.__name__} on {len(records)} records...")

        valid_records = []
        failed_records = []

        for record in tqdm(records, desc="Featurizing"):
            try:
                feat = self._featurize_one(record.smiles)
                if feat is not None:
                    record.features = feat
                    valid_records.append(record)
                else:
                    failed_records.append((record.mol_id, "Featurization returned None"))
            except Exception as e:
                logger.warning(f"Failed to featurize {record.smiles}: {e}")
                failed_records.append((record.mol_id, str(e)))

        # Report failure statistics
        if failed_records:
            logger.error(f"Featurization failed for {len(failed_records)}/{len(records)} records")
            if len(failed_records) > 10:
                logger.error(f"Sample failures: {failed_records[:5]}")

            # If failure rate exceeds 50%, raise an exception
            if len(failed_records) > len(records) * 0.5:
                raise ValueError(
                    f"Featurization failed for {len(failed_records)}/{len(records)} records. "
                    f"Check your SMILES strings and featurizer configuration."
                )

        logger.info(f"Featurization complete. {len(valid_records)}/{len(records)} succeeded.")
        return valid_records

    def _featurize_parallel(self, records: List[DataRecord]) -> List[DataRecord]:

        from multiprocessing import Pool
        from functools import partial

        logger.info(f"Running {self.__class__.__name__} on {len(records)} records (parallel, n_jobs={self.n_jobs})...")

        smiles_list = [r.smiles for r in records]

        # Create a partial function that binds self to the worker
        worker_func = partial(_worker_featurize, self)

        logger.info(f"Parallel featurization with {self.n_jobs} workers...")
        with Pool(processes=self.n_jobs) as pool:
            results = list(tqdm(
                pool.imap(worker_func, smiles_list),
                total=len(smiles_list),
                desc="Featurizing (parallel)"
            ))

        valid_records = []
        for record, (smiles, feat, error) in zip(records, results):
            if error:
                logger.warning(f"Failed to featurize {smiles}: {error}")
            elif feat is not None:
                record.features = feat
                valid_records.append(record)

        logger.info(f"Featurization complete. {len(valid_records)}/{len(records)} succeeded.")
        return valid_records

    def _featurize_gpu_mode(self, records: List[DataRecord]) -> List[DataRecord]:

        logger.info(f"Running {self.__class__.__name__} on {len(records)} records (GPU mode, device={self.device})...")


        batch_size = self._get_actual_batch_size()


        all_results = []
        failed_count = 0

        for i in tqdm(range(0, len(records), batch_size),
                      desc=f"Featurizing (GPU, batch={batch_size})"):
            batch_records = records[i:i+batch_size]
            batch_smiles = [r.smiles for r in batch_records]

            try:

                if hasattr(self, '_featurize_batch_gpu'):
                    features = self._featurize_batch_gpu(batch_smiles)
                else:

                    if self.verbose_timing:
                        logger.warning(f"{self.__class__.__name__} does not implement _featurize_batch_gpu, falling back to sequential")
                    features = [self._featurize_one(s) for s in batch_smiles]


                for record, feat in zip(batch_records, features):
                    if feat is not None:
                        record.features = feat
                        all_results.append(record)
                    else:
                        failed_count += 1
            except Exception as e:
                logger.error(f"Batch processing failed: {e}")
                # Fallback to sequential for this batch
                for record in batch_records:
                    try:
                        feat = self._featurize_one(record.smiles)
                        if feat is not None:
                            record.features = feat
                            all_results.append(record)
                        else:
                            failed_count += 1
                    except Exception as e2:
                        logger.warning(f"Failed to featurize {record.smiles}: {e2}")
                        failed_count += 1

        logger.info(f"Featurization complete. {len(all_results)}/{len(records)} succeeded ({failed_count} failed).")
        return all_results

    def _featurize_one(self, smiles: str):




        raise NotImplementedError

    def _featurize_batch_gpu(self, smiles_list: List[str]) -> List[Any]:





        return None
