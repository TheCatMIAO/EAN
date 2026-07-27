from typing import Any, Dict, Optional, Callable, List
import inspect
import logging

logger = logging.getLogger(__name__)


class Registry:




    def __init__(self, name: str):




        self._name = name
        self._module_dict: Dict[str, Any] = {}
        self._category_dict: Dict[str, List[str]] = {}

    def __len__(self):
        return len(self._module_dict)

    def __repr__(self):
        return f"<Registry '{self._name}': {list(self._module_dict.keys())}>"

    def register(self, name: Optional[str] = None, category: Optional[str] = None) -> Callable:

















        def _register(cls_or_func):
            module_name = name if name is not None else cls_or_func.__name__

            if module_name in self._module_dict:
                raise ValueError(f"{module_name} is already registered in {self._name}.")

            self._module_dict[module_name] = cls_or_func

            # Add to category if specified
            if category is not None:
                if category not in self._category_dict:
                    self._category_dict[category] = []
                self._category_dict[category].append(module_name)

            return cls_or_func

        return _register

    def get(self, name: str) -> Any:



        if name not in self._module_dict:
            raise KeyError(f"'{name}' is not found in {self._name}. "
                           f"Available: {list(self._module_dict.keys())}")
        return self._module_dict[name]

    def get_all(self, category: str) -> Dict[str, Any]:













        if category not in self._category_dict:
            logger.warning(f"Category '{category}' not found in {self._name}. "
                          f"Available categories: {list(self._category_dict.keys())}")
            return {}

        result = {}
        for module_name in self._category_dict[category]:
            result[module_name] = self._module_dict[module_name]
        return result

    def get_category(self, name: str) -> Optional[str]:









        if name not in self._module_dict:
            raise KeyError(f"'{name}' is not found in {self._name}.")

        for category, modules in self._category_dict.items():
            if name in modules:
                return category
        return None

    def list_categories(self) -> List[str]:






        return list(self._category_dict.keys())

    def build(self, config: Dict[str, Any], acceleration_config: Optional[Dict[str, Any]] = None, **kwargs) -> Any:













        if not isinstance(config, dict):
            raise TypeError(f"Config must be a dictionary, got {type(config)}")

        if 'type' not in config:
            raise KeyError(f"Config for {self._name} must contain a 'type' key.")

        obj_type = config['type']
        obj_cls = self.get(obj_type)


        params = config.get('params', {}).copy()


        if self._name == "Featurizer" and acceleration_config:
            params = self._inject_acceleration_params(params, acceleration_config)
            params = self._filter_featurizer_params(obj_cls, params)


        params.update(kwargs)

        try:
            return obj_cls(**params)
        except Exception as e:
            raise RuntimeError(f"Failed to instantiate {obj_type} from {self._name} with params {params}. "
                               f"Error: {e}") from e

    def _filter_featurizer_params(self, obj_cls: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Drop injected featurizer runtime parameters the constructor does not accept.

        Most maintained featurizers now accept BaseFeaturizer kwargs directly, but
        this keeps startup resilient for legacy implementations that still expose a
        narrower constructor signature.
        """
        try:
            signature = inspect.signature(obj_cls.__init__)
        except (TypeError, ValueError):
            return params

        accepts_var_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        if accepts_var_kwargs:
            return params

        supported = {
            name for name in signature.parameters.keys()
            if name != 'self'
        }
        filtered = {key: value for key, value in params.items() if key in supported}
        dropped = sorted(set(params.keys()) - set(filtered.keys()))
        if dropped:
            logger.warning(
                "Dropping unsupported featurizer params for %s: %s",
                getattr(obj_cls, '__name__', str(obj_cls)),
                dropped,
            )
        return filtered

    def _inject_acceleration_params(self, featurizer_params: Dict[str, Any],
                                     acceleration_config: Dict[str, Any]) -> Dict[str, Any]:












        if not acceleration_config.get('enabled', False):

            return featurizer_params


        params = featurizer_params.copy()


        if 'use_gpu' not in params:
            params['use_gpu'] = acceleration_config.get('use_gpu', False)

        if 'device' not in params and params.get('use_gpu', False):
            params['device'] = acceleration_config.get('gpu_device', 'cuda')


        if 'batch_size' not in params:
            params['batch_size'] = acceleration_config.get('batch_size', 32)


        if 'n_jobs' not in params:
            params['n_jobs'] = acceleration_config.get('n_jobs', 1)


        if 'verbose_timing' not in params:
            params['verbose_timing'] = acceleration_config.get('verbose_timing', False)

        if params.get('verbose_timing', False):
            logger.info(f"Acceleration params injected for featurizer: use_gpu={params.get('use_gpu')}, "
                       f"device={params.get('device')}, batch_size={params.get('batch_size')}, "
                       f"n_jobs={params.get('n_jobs')}")

        return params





DATASETS = Registry("Dataset")


FEATURIZERS = Registry("Featurizer")


SPLITTERS = Registry("Splitter")


MODELS = Registry("Model")


LOSSES = Registry("Loss")


TRAINERS = Registry("Trainer")


METRICS = Registry("Metric")


MMP_METRICS = Registry("MMPMetric")


AC_METRICS = Registry("ACMetric")

