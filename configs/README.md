# Configurations

- `paper/` contains three-seed EAN configurations for the 11 molecular property
  datasets.
- `baselines/` contains the four experts used by EAN.
- `ablations/components/` contains the ToxCast and Lipo component ablations
  reported in the paper.
- `ablations/routing_conditioning/` controls whether routing varies with
  molecules, endpoints, or neither.
- `ablations/expert_pool/` removes one expert and refits the router.
- `analysis/toxcast_runs.example.json` is the manifest template for the three
  EAN ToxCast runs used by the endpoint and routing analyses. Copy it to the
  Git-ignored `analysis/toxcast_runs.json` before adding generated run paths.

All paths are relative to the repository root. Each EAN configuration declares
the required precomputed evidence directory in `featurizer.params.evidence_dir`.
Most use `evidence/<dataset>/`; Lipo uses its canonical OGB name.

The EAN implementation uses the following router defaults when a field is
omitted:

| Configuration field | Default | Meaning |
|---|---:|---|
| `gate_activation` | `softmax` | Normalize router scores with softmax |
| `alpha_temperature` | `1.0` | Temperature applied to router scores |
| `learned_alpha_weight` | `1.0` | Contribution of learned routing weights in the fusion |

The implementation also supports alternative normalizations, temperatures, and
weight blending. The files under `paper/` record the dataset-specific settings
used for the reported results. Use those complete files when reproducing a
paper table.
