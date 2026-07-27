"""
Intelligent parameter injection for model configuration.

This module provides smart parameter injection to replace hardcoded
parameter logic in main.py.
"""

from typing import Dict, Any, Optional
import inspect
import logging

logger = logging.getLogger(__name__)


class ParameterInjector:
    """Intelligent parameter injection helper."""

    # Parameter mapping rules: parameter name -> source
    PARAMETER_SOURCES = {
        'input_dim': 'featurizer',
        'num_classes': 'task_type',
        'task_type': 'config',
        'output_dim': 'config',
    }

    def __init__(self, config: Dict[str, Any], runtime_context: Dict[str, Any]):
        """
        Initialize the parameter injector.

        Args:
            config: Experiment configuration
            runtime_context: Runtime context such as input_dim, task_type
        """
        self.config = config
        self.runtime_context = runtime_context

    def inject_parameters(self, model_cls, base_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Intelligently inject parameters into model configuration.

        Args:
            model_cls: Model class
            base_params: Base parameters from configuration file

        Returns:
            Complete parameter dictionary with injections applied
        """
        # Get model class's parameter signature
        signature = inspect.signature(model_cls.__init__)
        model_params = set(signature.parameters.keys()) - {'self'}

        # Merge configuration parameters and runtime context
        all_params = base_params.copy()

        # Smart injection: inject based on what the model needs
        if 'input_dim' in model_params and 'input_dim' not in all_params:
            if 'input_dim' in self.runtime_context and self.runtime_context['input_dim'] is not None:
                all_params['input_dim'] = self.runtime_context['input_dim']
                logger.info(f"✓ Auto-injected input_dim={self.runtime_context['input_dim']}")

        if 'task_type' in model_params and 'task_type' not in all_params:
            if 'task_type' in self.runtime_context:
                all_params['task_type'] = self.runtime_context['task_type']
                logger.info(f"✓ Auto-injected task_type={self.runtime_context['task_type']}")

        # Handle other common parameters
        if 'num_classes' in model_params and 'num_classes' not in all_params:
            # Infer from config or set default
            if 'num_classes' in self.runtime_context:
                all_params['num_classes'] = self.runtime_context['num_classes']
            else:
                # Default to binary classification
                all_params['num_classes'] = 2
                logger.info("✓ Auto-injected num_classes=2 (default)")

        if 'output_dim' in model_params and 'output_dim' not in all_params:
            # Default to 1 for regression
            all_params['output_dim'] = 1
            logger.info("✓ Auto-injected output_dim=1 (default)")

        return all_params

    @classmethod
    def detect_task_type(cls, config: Dict[str, Any]) -> str:
        """
        Auto-detect task type from configuration.

        Args:
            config: Experiment configuration

        Returns:
            'regression' or 'classification'
        """
        # Detect from dataset configuration
        task_type = config.get('dataset', {}).get('params', {}).get('task_type', 'regression')
        logger.debug(f"Detected task type: {task_type}")
        return task_type

    @classmethod
    def detect_input_dim(cls, records) -> Optional[int]:
        """
        Auto-detect input dimension from featurized records.

        Args:
            records: Featurized records

        Returns:
            Input dimension or None if detection fails
        """
        if not records:
            return None

        sample_feat = records[0].features
        if sample_feat is None:
            return None

        # Handle different feature types
        if hasattr(sample_feat, 'shape'):
            # numpy array or similar
            if len(sample_feat.shape) == 1:
                return sample_feat.shape[0]
            elif len(sample_feat.shape) == 2:
                return sample_feat.shape[1]
            else:
                logger.warning(f"Unexpected feature shape: {sample_feat.shape}")
                return None
        elif hasattr(sample_feat, 'x') and getattr(sample_feat, 'x', None) is not None:
            graph_x = sample_feat.x
            if hasattr(graph_x, 'shape') and len(graph_x.shape) == 2:
                return graph_x.shape[1]
            logger.warning(f"Unexpected graph feature shape: {getattr(graph_x, 'shape', None)}")
            return None
        elif isinstance(sample_feat, list):
            return len(sample_feat)
        else:
            logger.warning(f"Cannot auto-detect input dimension from feature type: {type(sample_feat)}")
            return None