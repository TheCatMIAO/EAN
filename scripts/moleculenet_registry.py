"""Canonical MoleculeNet benchmark registry.

This module is the single source of truth for the 11-dataset benchmark matrix:
dataset naming, task type, endpoint lists, primary metrics, and baseline order.
Keep lightweight metadata here so generation, aggregation, and documentation do
not drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


SEEDS = [42, 1337, 2024]


CLS_METRICS = ["roc_auc", "pr_auc", "accuracy", "mcc"]
REG_METRICS = ["rmse", "mae", "r2", "pearson"]


TOX21_TARGETS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]


SIDER_TARGETS = [
    "Hepatobiliary disorders",
    "Metabolism and nutrition disorders",
    "Product issues",
    "Eye disorders",
    "Investigations",
    "Musculoskeletal and connective tissue disorders",
    "Gastrointestinal disorders",
    "Social circumstances",
    "Immune system disorders",
    "Reproductive system and breast disorders",
    "Neoplasms benign, malignant and unspecified (incl cysts and polyps)",
    "General disorders and administration site conditions",
    "Endocrine disorders",
    "Surgical and medical procedures",
    "Vascular disorders",
    "Blood and lymphatic system disorders",
    "Skin and subcutaneous tissue disorders",
    "Congenital, familial and genetic disorders",
    "Infections and infestations",
    "Respiratory, thoracic and mediastinal disorders",
    "Psychiatric disorders",
    "Renal and urinary disorders",
    "Pregnancy, puerperium and perinatal conditions",
    "Ear and labyrinth disorders",
    "Cardiac disorders",
    "Nervous system disorders",
    "Injury, poisoning and procedural complications",
]


MUV_TARGETS = [
    "MUV-466", "MUV-548", "MUV-600", "MUV-644", "MUV-652", "MUV-689",
    "MUV-692", "MUV-712", "MUV-713", "MUV-733", "MUV-737", "MUV-810",
    "MUV-832", "MUV-846", "MUV-852", "MUV-858", "MUV-859",
]


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    ogb_name: str
    display_name: str
    task_type: str
    is_multitask: bool
    primary_metric: str
    metrics: List[str]
    target_cols: Optional[List[str]] = None
    n_tasks: Optional[int] = None
    notes: str = ""


DATASETS: Dict[str, DatasetSpec] = {
    "bbbp": DatasetSpec(
        key="bbbp",
        ogb_name="bbbp",
        display_name="BBBP",
        task_type="classification",
        is_multitask=False,
        primary_metric="test_roc_auc",
        metrics=CLS_METRICS,
        n_tasks=1,
        notes="Blood-brain barrier penetration.",
    ),
    "bace": DatasetSpec(
        key="bace",
        ogb_name="bace",
        display_name="BACE",
        task_type="classification",
        is_multitask=False,
        primary_metric="test_roc_auc",
        metrics=CLS_METRICS,
        n_tasks=1,
        notes="BACE-1 inhibition.",
    ),
    "hiv": DatasetSpec(
        key="hiv",
        ogb_name="hiv",
        display_name="HIV",
        task_type="classification",
        is_multitask=False,
        primary_metric="test_roc_auc",
        metrics=CLS_METRICS,
        n_tasks=1,
        notes="Imbalanced antiviral activity benchmark; PR-AUC is tracked as secondary.",
    ),
    "tox21": DatasetSpec(
        key="tox21",
        ogb_name="tox21",
        display_name="Tox21",
        task_type="classification",
        is_multitask=True,
        primary_metric="test_mean_roc_auc",
        metrics=CLS_METRICS,
        target_cols=TOX21_TARGETS,
        n_tasks=12,
    ),
    "toxcast": DatasetSpec(
        key="toxcast",
        ogb_name="toxcast",
        display_name="ToxCast",
        task_type="classification",
        is_multitask=True,
        primary_metric="test_mean_roc_auc",
        metrics=CLS_METRICS,
        target_cols=None,
        n_tasks=617,
        notes="Targets are auto-inferred from OGB mol.csv.gz.",
    ),
    "sider": DatasetSpec(
        key="sider",
        ogb_name="sider",
        display_name="SIDER",
        task_type="classification",
        is_multitask=True,
        primary_metric="test_mean_roc_auc",
        metrics=CLS_METRICS,
        target_cols=SIDER_TARGETS,
        n_tasks=27,
    ),
    "clintox": DatasetSpec(
        key="clintox",
        ogb_name="clintox",
        display_name="ClinTox",
        task_type="classification",
        is_multitask=True,
        primary_metric="test_mean_roc_auc",
        metrics=CLS_METRICS,
        target_cols=["FDA_APPROVED", "CT_TOX"],
        n_tasks=2,
    ),
    "muv": DatasetSpec(
        key="muv",
        ogb_name="muv",
        display_name="MUV",
        task_type="classification",
        is_multitask=True,
        primary_metric="test_mean_roc_auc",
        metrics=CLS_METRICS,
        target_cols=MUV_TARGETS,
        n_tasks=17,
        notes="Extreme class imbalance; PR-AUC is tracked as a secondary metric.",
    ),
    "esol": DatasetSpec(
        key="esol",
        ogb_name="esol",
        display_name="ESOL",
        task_type="regression",
        is_multitask=False,
        primary_metric="test_rmse",
        metrics=REG_METRICS,
        n_tasks=1,
    ),
    "freesolv": DatasetSpec(
        key="freesolv",
        ogb_name="freesolv",
        display_name="FreeSolv",
        task_type="regression",
        is_multitask=False,
        primary_metric="test_rmse",
        metrics=REG_METRICS,
        n_tasks=1,
    ),
    "lipo": DatasetSpec(
        key="lipo",
        ogb_name="lipophilicity",
        display_name="Lipophilicity",
        task_type="regression",
        is_multitask=False,
        primary_metric="test_rmse",
        metrics=REG_METRICS,
        n_tasks=1,
        notes="Reported as lipo; OGB data directory/name is lipophilicity.",
    ),
}


DATASET_ORDER = list(DATASETS.keys())
PRIMARY_METRIC_BY_DATASET = {key: spec.primary_metric for key, spec in DATASETS.items()}
DATASET_ALIASES = {"lipophilicity": "lipo"}


def normalize_dataset_key(name: str) -> str:
    """Return the canonical 11-benchmark key for a dataset name."""
    key = name.lower()
    return DATASET_ALIASES.get(key, key)


def metric_direction(metric: str) -> str:
    """Return 'higher' or 'lower' for a metric key."""
    if metric.endswith("rmse") or metric.endswith("mae") or "mse" in metric:
        return "lower"
    return "higher"


def n_tasks_for_dataset(dataset_key: str) -> int:
    spec = DATASETS[normalize_dataset_key(dataset_key)]
    if spec.n_tasks is None:
        raise ValueError(f"n_tasks is not registered for {dataset_key!r}")
    return spec.n_tasks
