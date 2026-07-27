# EAN

Official implementation of **EAN: Evidence Arbitration Network for Molecular
Property Prediction**.

EAN combines independently trained molecular property predictors at the
prediction level. The released expert pool contains ChemBERTa, AttentiveFP
(AFP), Uni-Mol, and a random forest trained on physicochemical descriptor
vectors (PDV-RF). EAN keeps these predictors frozen and learns expert weights
for each molecule and endpoint from their predictions, prediction uncertainty,
molecular context, and expert disagreement.

Each benchmark dataset has its own EAN training and evaluation run. The paper
reports results from 11 dataset-specific EAN models.

## Repository contents

```text
EAN/
├── main.py                         # configuration-driven experiment runner
├── src/
│   ├── models/evidence_arbitration.py
│   ├── features/evidence_featurizer.py
│   ├── data/                       # MoleculeNet loading and fixed split support
│   ├── models/                     # EAN and the four expert implementations
│   └── trainers/                   # single-task and multi-task training
├── configs/
│   ├── paper/                      # three-seed EAN configurations
│   ├── baselines/                  # ChemBERTa, AFP, Uni-Mol, and PDV-RF
│   ├── ablations/                  # component, conditioning, and robustness runs
│   └── analysis/                   # ToxCast analysis manifest
├── scripts/
│   ├── arbitration/                # OOF evidence generation and integrity checks
│   ├── analysis/                   # ToxCast statistics and analysis
│   ├── download_ogb_moleculenet.sh # download fixed benchmark splits
│   └── moleculenet_registry.py     # benchmark and seed metadata
└── environment.yml                 # Conda environment specification
```

The repository contains EAN, its four expert implementations, the training
workflow, OOF evidence generation, ToxCast analysis, and released
configurations. The paper's external comparison methods use their official
implementations.

## Environment

The experiments were run with Python 3.8, PyTorch 1.13.1, RDKit 2024.03.5,
scikit-learn 1.3.2, PyTorch Geometric 2.6.1, Transformers 4.46.3, and
Uni-Mol Tools 0.1.4.post1. Create the supported Conda environment with the
provided environment file. For GPU runs, install a PyTorch build that matches
the local CUDA runtime.

```bash
conda env create -f environment.yml
conda activate ean
```

The environment is defined with Conda in `environment.yml`. Uni-Mol Tools is
installed through the `pip` subsection inside that Conda environment. A
separate environment for Uni-Mol evidence generation is recommended when its
dependencies conflict with the main environment.

## Data

Download the 11 MoleculeNet datasets and their fixed OGB scaffold splits:

```bash
bash scripts/download_ogb_moleculenet.sh
```

The command writes data under `data/external/ogb/`. Dataset files are ignored
by Git. ToxCast assay-context analyses additionally require EPA invitroDB v4.3
annotations. Obtain the
[ToxCast Database invitroDB v4.3 release](https://doi.org/10.23645/EPACOMPTOX.6062623.V14)
from the U.S. Environmental Protection Agency and place its files under
`data/external/comptox/invitrodb_v4_3/`. An alternative location can be passed
to `scripts/analysis/prepare_toxcast_annotations.py` with `--epa-dir`.
The annotation step reads `assay_annotations_combined.csv` and
`assay_target_mappings.csv` from that directory. Rows with empty or invalid
SMILES are skipped by the OGB loader before feature extraction.

## Pretrained experts

ChemBERTa configurations expect the model files at:

```text
models/huggingface/seyonec/PubChem10M_SMILES_BPE_450k/
```

Download the corresponding Hugging Face model into that directory before
running ChemBERTa. ChemBERTa and Uni-Mol use their corresponding pretrained
model assets. Uni-Mol Tools loads its pretrained checkpoint at runtime and
reuses cached model assets.

## Reproduction workflow

The released workflow has four stages:

1. Download each MoleculeNet dataset and its fixed OGB scaffold split.
2. Train each molecular expert with five-fold cross-validation on the training
   split and save one OOF prediction for every training molecule.
3. Refit each expert on the complete training split and save validation and
   test predictions.
4. Train EAN on the OOF evidence, select its checkpoint on the validation
   split, and evaluate it once on the test split.

Every reported setting uses seeds `42`, `1337`, and `2024`. The expert order is
fixed as ChemBERTa, AFP, Uni-Mol, and PDV-RF.

### Generate out-of-fold expert evidence

EAN is trained with five-fold out-of-fold (OOF) predictions on the training
split. Each expert is then refitted on the full training split to predict the
validation and test splits. The output is one NPZ evidence file for every
dataset, expert, and seed.

For example:

```bash
python scripts/arbitration/collect_oof.py \
  --dataset bbbp \
  --expert pdv_rf \
  --seed 42 \
  --k 5 \
  --task-type classification
```

Generate evidence for all four experts and each seed in `42`, `1337`, and
`2024`. By default, the collector writes these files under:

```text
evidence/<canonical-dataset-name>/<expert>_seed<seed>.npz
```

The canonical directory for Lipo is `evidence/lipophilicity/`. For every
dataset, follow the `evidence_dir` value in the selected EAN configuration.
The collector's `--out-dir` option can reproduce the required directory
layout.
For BACE, use `scripts/arbitration/run_bace_paper_oof.py`, which records the
batch size and Uni-Mol settings used for the reported expert evidence.

The integrity checker detects duplicated evidence across nominally different
seeds:

```bash
python scripts/arbitration/audit_oof_seeds.py --help
```

### Evidence file format

Each NPZ evidence file contains:

- `mol_id`
- `split_tag`
- `pred`
- `uncertainty`
- protocol metadata

For classification, uncertainty is normalized binary entropy. For PDV-RF
regression, uncertainty is normalized variance across tree predictions.
For regression, PDV-RF supplies normalized tree variance as its uncertainty
input, while the other experts use zero in this channel.

### Train EAN

Run one released configuration:

```bash
python main.py --config configs/paper/bbbp/seed42.yaml
```

Use `scripts/runners/run_training.py` to override the output directory or GPU:

```bash
python scripts/runners/run_training.py \
  --config configs/paper/toxcast/seed42.yaml \
  --gpu 0 \
  --output-dir results/toxcast
```

The configurations use repository-relative data, evidence, and output paths.
Trainer devices use the portable `cuda` setting. Scientific hyperparameters
match the reported experiments.

### Released configurations and ablations

`configs/paper/<dataset>/seed<seed>.yaml` contains the EAN settings used for
the reported experiments. `configs/baselines/` contains the corresponding
configurations for the four expert predictors.

The ablation configurations are organized as follows:

- `configs/ablations/components/` contains reliability, expert disagreement,
  and conditioning ablations.
- `configs/ablations/routing_conditioning/` controls whether routing varies
  across molecules, endpoints, or neither.
- `configs/ablations/expert_pool/` removes one expert and refits the router.

The router defaults to softmax normalization with temperature 1 and fully
learned weights. The corresponding paper configurations record the
dataset-specific settings. See
[`configs/README.md`](configs/README.md) for the default fields and override
rules.

## Reproduce ToxCast analyses

After the three ToxCast runs finish, copy the example manifest and replace its
placeholder run directories with the generated repository-relative paths:

```bash
cp configs/analysis/toxcast_runs.example.json \
  configs/analysis/toxcast_runs.json
```

Then run the principal analysis sequence:

```bash
python scripts/analysis/toxcast_endpoint_audit.py \
  --manifest configs/analysis/toxcast_runs.json
python scripts/analysis/prepare_toxcast_annotations.py
python scripts/analysis/export_analyze_toxcast_routing_validation.py
python scripts/analysis/intervene_toxcast_experts.py \
  --manifest configs/analysis/toxcast_runs.json
python scripts/analysis/analyze_toxcast_expert_pool.py \
  --manifest configs/analysis/toxcast_runs.json
```

The analysis stages and principal outputs are:

| Stage | Script | Main output |
|---|---|---|
| Endpoint metrics | `toxcast_endpoint_audit.py` | Endpoint-level expert and EAN metrics |
| Assay annotation mapping | `prepare_toxcast_annotations.py` | EPA assay categories and target families |
| Routing export | `export_analyze_toxcast_routing_validation.py` | Molecule, endpoint, and expert routing summaries |
| Prediction interventions | `intervene_toxcast_experts.py` | Shuffling and masking results |
| Expert pool adaptation | `analyze_toxcast_expert_pool.py` | Paired EAN-3 and equal-weight fusion metrics |

The analysis scripts consume trained EAN runs, expert evidence, and EPA
annotations. They write intermediate tables under
`results/analysis/toxcast/`.

## Reproducibility notes

- Keep the OGB train, validation, and test scaffold splits unchanged.
- Generate OOF evidence from the training split.
- Train EAN on OOF predictions from each expert.
- Keep expert order fixed as ChemBERTa, AFP, Uni-Mol, and PDV-RF.
- Classification fusion is performed in logit space. Regression fusion is
  performed in prediction space.
- Missing endpoint labels are excluded by the multi-task trainers and metrics.

## Generated local directories

Reproduction creates the following directories:

```text
data/
models/
evidence/
results/
logs/
```

## License

EAN is released under the MIT License. Third-party datasets and pretrained
models remain subject to their own licenses and terms.
