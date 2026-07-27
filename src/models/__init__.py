"""
QSAR Model Modules

Models register themselves with the MODELS registry on import. The actual
loading is driven by ``ComponentDiscovery`` (see ``src/core/component_discovery.py``),
which walks this package and imports submodules one-by-one. Discovery is
resilient to individual modules failing to import — e.g. a model that requires
``torch`` won't break an sklearn-only install.

Keep this file thin on purpose: eager imports here would force every optional
dependency (torch, torch_geometric, transformers) at framework startup.
"""
