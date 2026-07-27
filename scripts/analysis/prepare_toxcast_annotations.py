#!/usr/bin/env python3
"""Map OGB ToxCast endpoints to EPA invitrodb v4.3 assay annotations.

Automatic mappings are deliberately conservative. Fuzzy candidates are exported
for review but never receive EPA biology fields unless an exact, normalized, or
explicitly documented alias rule resolves them uniquely.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OGB = ROOT / "data/external/ogb/toxcast/mapping/mol.csv.gz"
DEFAULT_EPA = ROOT / "data/external/comptox/invitrodb_v4_3"
DEFAULT_OUTPUT = ROOT / "results/analysis/toxcast/endpoints"

DIRECTION_RE = re.compile(r"_(up|dn|down|positive|negative)$", re.IGNORECASE)
HOUR_RE = re.compile(r"_(1|6|24|48|72)h(?=_|$)", re.IGNORECASE)

EXPLICIT_ALIASES = {
    "ACEA_T47D_80hr_Positive": "ACEA_ER_80hr",
    "APR_HepG2_OxidativeStress_24h_up": "APR_HepG2_P-H2AX_24hr",
    "APR_HepG2_OxidativeStress_72h_up": "APR_HepG2_P-H2AX_72hr",
    "OT_ERa_EREGFP_0120": "OT_ERa_GFPERaERE_0120",
    "OT_ERa_EREGFP_0480": "OT_ERa_GFPERaERE_0480",
}

EPA_COLUMNS = [
    "aeid",
    "aid",
    "asid",
    "assay_name",
    "assay_desc",
    "timepoint_hr",
    "ncbi_taxon_id",
    "organism",
    "tissue",
    "cell_format",
    "cell_short_name",
    "cell_growth_mode",
    "assay_format_type",
    "assay_format_type_sub",
    "content_readout_type",
    "assay_source_name",
    "assay_source_long_name",
    "assay_component_name",
    "assay_component_desc",
    "assay_component_target_desc",
    "parameter_readout_type",
    "assay_design_type",
    "assay_design_type_sub",
    "biological_process_target",
    "detection_technology_type",
    "detection_technology_type_sub",
    "detection_technology",
    "technological_target_type",
    "technological_target_type_sub",
    "assay_component_endpoint_name",
    "assay_component_endpoint_desc",
    "assay_function_type",
    "normalized_data_type",
    "burst_assay",
    "signal_direction",
    "intended_target_type",
    "intended_target_type_sub",
    "intended_target_family",
    "intended_target_family_sub",
    "cell_viability_assay",
    "data_usability",
]


def normalize_endpoint(name: str) -> str:
    normalized = DIRECTION_RE.sub("", name)
    normalized = HOUR_RE.sub(lambda match: f"_{match.group(1)}hr", normalized)
    return normalized.lower()


def endpoint_direction(name: str) -> str:
    match = DIRECTION_RE.search(name)
    return match.group(1).lower() if match else ""


def clean_values(series: pd.Series) -> list[str]:
    values = {
        str(value).strip()
        for value in series
        if pd.notna(value) and str(value).strip() and str(value).lower() != "nan"
    }
    return sorted(values)


def aggregate_targets(targets: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for aeid, group in targets.groupby("aeid", dropna=False):
        symbols = clean_values(group["official_symbol"])
        names = clean_values(group["official_full_name"])
        target_refs = clean_values(
            group.apply(
                lambda row: (
                    f"{row['target_type']}:{row['target_id']}"
                    if pd.notna(row["target_type"]) and pd.notna(row["target_id"])
                    else ""
                ),
                axis=1,
            )
        )
        rows.append(
            {
                "aeid": aeid,
                "target_gene_symbols": ";".join(symbols),
                "target_gene_names": ";".join(names),
                "target_references": ";".join(target_refs),
            }
        )
    return pd.DataFrame(rows)


def mechanism_category(row: pd.Series) -> str:
    if row.get("mapping_method") == "unresolved":
        return "unresolved_annotation"
    fields = [
        "assay_component_endpoint_name",
        "assay_function_type",
        "assay_design_type",
        "assay_design_type_sub",
        "biological_process_target",
        "technological_target_type",
        "technological_target_type_sub",
        "intended_target_type",
        "intended_target_type_sub",
        "intended_target_family",
        "intended_target_family_sub",
        "target_gene_symbols",
        "organism",
        "tissue",
    ]
    text = " ".join(str(row.get(field, "")) for field in fields).lower()
    viability = str(row.get("cell_viability_assay", "")).strip() in {"1", "1.0"}

    if viability or any(term in text for term in ("viability", "cytotoxic", "cell loss", "cell death")):
        return "viability_cytotoxicity"
    if "nuclear receptor" in text or any(
        term in text
        for term in (
            "estrogen receptor",
            "androgen receptor",
            "glucocorticoid receptor",
            "thyroid receptor",
        )
    ):
        return "endocrine_nuclear_receptor"
    if any(term in text for term in ("zebrafish", "embryo", "developmental", "terat")):
        return "developmental_phenotype"
    if any(term in text for term in ("dna damage", "oxidative stress", "stress kinase", "p-h2ax", "h2ax")):
        return "stress_dna_damage"
    if any(term in text for term in ("cell cycle", "proliferation", "mitotic", "microtubule")):
        return "cell_cycle_proliferation"
    if any(term in text for term in ("immune", "inflamm", "cytokine", "interleukin", "chemokine")):
        return "immune_inflammation"
    if any(term in text for term in ("metabol", "enzyme", "transporter", "cyp", "ugt", "abc")):
        return "metabolism_transport"
    if str(row.get("target_gene_symbols", "")).strip():
        return "molecular_target_signaling"
    return "other_or_phenotypic"


def candidate_names(name: str, epa_names: list[str], limit: int = 3) -> str:
    family = name.split("_", 1)[0]
    pool = [candidate for candidate in epa_names if candidate.startswith(family + "_")]
    if not pool:
        pool = epa_names
    matches = difflib.get_close_matches(name, pool, n=limit, cutoff=0.45)
    return ";".join(matches)


def build_mapping(ogb_names: list[str], annotations: pd.DataFrame) -> pd.DataFrame:
    annotations = annotations.copy()
    annotations["assay_component_endpoint_name"] = (
        annotations["assay_component_endpoint_name"].fillna("").astype(str)
    )
    names = annotations["assay_component_endpoint_name"].tolist()

    exact_index: dict[str, list[int]] = defaultdict(list)
    normalized_index: dict[str, list[int]] = defaultdict(list)
    descriptions = annotations["assay_component_endpoint_desc"].fillna("").astype(str)
    for index, name in enumerate(names):
        exact_index[name].append(index)
        normalized_index[normalize_endpoint(name)].append(index)

    rows: list[dict[str, Any]] = []
    for task_idx, ogb_name in enumerate(ogb_names):
        matched_index = None
        method = "unresolved"
        confidence = "unresolved"

        exact_hits = exact_index.get(ogb_name, [])
        normalized_hits = normalized_index.get(normalize_endpoint(ogb_name), [])
        if len(exact_hits) == 1:
            matched_index = exact_hits[0]
            method = "exact_endpoint_name"
            confidence = "high"
        elif len(normalized_hits) == 1:
            matched_index = normalized_hits[0]
            method = "normalized_direction_and_time"
            confidence = "high"
        else:
            description_hits = [
                index
                for index, description in enumerate(descriptions)
                if ogb_name in description
            ]
            if len(description_hits) == 1:
                matched_index = description_hits[0]
                method = "exact_name_in_epa_description"
                confidence = "medium"
            elif ogb_name in EXPLICIT_ALIASES:
                alias_hits = exact_index.get(EXPLICIT_ALIASES[ogb_name], [])
                if len(alias_hits) == 1:
                    matched_index = alias_hits[0]
                    method = "documented_explicit_alias"
                    confidence = "medium"
            elif ogb_name.startswith("Tanguay_ZF_120hpf_"):
                base = DIRECTION_RE.sub("", ogb_name)
                alias_hits = exact_index.get(base + "_legacy", [])
                if len(alias_hits) == 1:
                    matched_index = alias_hits[0]
                    method = "epa_legacy_suffix_alias"
                    confidence = "medium"

        result: dict[str, Any] = {
            "task_idx": task_idx,
            "endpoint": ogb_name,
            "ogb_direction_suffix": endpoint_direction(ogb_name),
            "mapping_method": method,
            "mapping_confidence": confidence,
            "candidate_endpoint_names": "",
        }
        if matched_index is None:
            result["candidate_endpoint_names"] = candidate_names(ogb_name, names)
            for column in EPA_COLUMNS:
                result[column] = pd.NA
        else:
            source = annotations.iloc[matched_index]
            for column in EPA_COLUMNS:
                result[column] = source.get(column, pd.NA)
            epa_direction = str(source.get("signal_direction", "")).lower()
            result["direction_collapsed_in_epa_v4_3"] = bool(
                result["ogb_direction_suffix"]
                and result["ogb_direction_suffix"] not in epa_direction
            )
        rows.append(result)

    frame = pd.DataFrame(rows)
    if "direction_collapsed_in_epa_v4_3" not in frame:
        frame["direction_collapsed_in_epa_v4_3"] = False
    frame["direction_collapsed_in_epa_v4_3"] = (
        frame["direction_collapsed_in_epa_v4_3"].fillna(False).astype(bool)
    )
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ogb-csv", type=Path, default=DEFAULT_OGB)
    parser.add_argument("--epa-dir", type=Path, default=DEFAULT_EPA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--audit-summary",
        type=Path,
        default=DEFAULT_OUTPUT / "endpoint_audit_summary.csv",
    )
    args = parser.parse_args()

    header = pd.read_csv(args.ogb_csv, nrows=0).columns.tolist()
    ogb_names = [
        column for column in header if column not in {"smiles", "mol_id", "split_tag"}
    ]
    if len(ogb_names) != 617:
        raise RuntimeError(f"Expected 617 OGB ToxCast endpoints, got {len(ogb_names)}")

    annotations = pd.read_csv(args.epa_dir / "assay_annotations_combined.csv")
    targets = pd.read_csv(args.epa_dir / "assay_target_mappings.csv")
    mapping = build_mapping(ogb_names, annotations)
    mapping = mapping.merge(aggregate_targets(targets), on="aeid", how="left")
    for column in ("target_gene_symbols", "target_gene_names", "target_references"):
        mapping[column] = mapping[column].fillna("")
    mapping["mechanism_category"] = mapping.apply(mechanism_category, axis=1)

    if args.audit_summary.exists():
        audit = pd.read_csv(args.audit_summary)
        mapping = mapping.merge(audit, on=["task_idx", "endpoint"], how="left")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "toxcast_endpoint_biology_metadata.csv"
    unresolved = args.output_dir / "toxcast_endpoint_mapping_unresolved.csv"
    report_path = args.output_dir / "toxcast_endpoint_mapping_report.json"
    mapping.to_csv(output, index=False)
    mapping[mapping["mapping_method"] == "unresolved"].to_csv(unresolved, index=False)

    method_counts = Counter(mapping["mapping_method"])
    report = {
        "n_ogb_endpoints": len(mapping),
        "n_mapped": int((mapping["mapping_method"] != "unresolved").sum()),
        "n_unresolved": int((mapping["mapping_method"] == "unresolved").sum()),
        "mapping_method_counts": dict(sorted(method_counts.items())),
        "n_with_gene_symbol": int(mapping["target_gene_symbols"].astype(bool).sum()),
        "mechanism_category_counts": dict(
            sorted(Counter(mapping["mechanism_category"]).items())
        ),
        "source_manifest": str(
            (args.epa_dir / "source_manifest.json").relative_to(ROOT)
        ),
        "fuzzy_candidates_are_annotations": False,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"[mapping] wrote {output.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
