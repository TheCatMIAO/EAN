"""
Auto-discovery mechanism for QSAR project components.

This module provides automatic component discovery to replace hardcoded imports,
enabling zero-code-modification addition of new components.
"""

import importlib
import pkgutil
from pathlib import Path
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class ComponentDiscovery:
    """Auto-discover and register all components in the project."""

    def __init__(self, base_package: str = "src"):
        """
        Initialize the component discovery system.

        Args:
            base_package: Base package name to discover components from
        """
        self.base_package = base_package
        self._discovered = False
        self._discovery_cache = {}

    def discover_all(self, categories: Optional[List[str]] = None) -> Dict[str, int]:
        """
        Discover and register all components.

        Args:
            categories: Component categories to discover, such as ['models', 'features', 'data']
                      If None, discovers all categories

        Returns:
            Dictionary mapping category names to the number of components discovered
        """
        if self._discovered:
            logger.debug("Using cached discovery results")
            return self._discovery_cache

        if categories is None:
            categories = ['models', 'features', 'data', 'trainers', 'splitters',
                       'evaluation', 'losses', 'utils']

        results = {}
        for category in categories:
            module_path = f"{self.base_package}.{category}"
            count = self._discover_category(module_path)
            results[category] = count

        self._discovered = True
        self._discovery_cache = results

        # Report discovery results
        total = sum(results.values())
        logger.info(f"✅ Auto-discovered {total} components across {len(categories)} categories")
        for category, count in results.items():
            if count > 0:
                logger.info(f"  - {category}: {count} components")

        return results

    def _discover_category(self, module_path: str) -> int:
        """
        Discover all components in a specific category.

        Args:
            module_path: Module path to discover (e.g., 'src.models')

        Returns:
            Number of modules successfully imported
        """
        try:
            # Import the package
            package = importlib.import_module(module_path)

            # Handle namespace packages (no __file__ attribute)
            if not hasattr(package, '__file__') or package.__file__ is None:
                # For namespace packages, try to find the package path from __spec__
                if hasattr(package, '__spec__') and package.__spec__ and hasattr(package.__spec__, 'submodule_search_locations'):
                    search_locations = package.__spec__.submodule_search_locations
                    if search_locations:
                        package_path = Path(search_locations[0])
                    else:
                        logger.debug(f"Skipping {module_path}: namespace package with no search locations")
                        return 0
                else:
                    logger.debug(f"Skipping {module_path}: not a package module")
                    return 0
            else:
                package_path = Path(package.__file__).parent

            # Check if directory exists
            if not package_path.exists():
                logger.debug(f"Package path does not exist: {package_path}")
                return 0

            count = 0
            # Iterate through all modules in the package
            for _, name, _ in pkgutil.iter_modules([str(package_path)]):
                # Skip private modules
                if not name.startswith('_'):
                    try:
                        # Import the module to trigger @decorator registration
                        importlib.import_module(f"{module_path}.{name}")
                        count += 1
                        logger.debug(f"  ✓ Discovered {module_path}.{name}")
                    except Exception as e:
                        # Duplicate registrations can happen in legacy / alternate modules.
                        # Keep discovery resilient without surfacing them as startup warnings.
                        if isinstance(e, ValueError) and 'already registered' in str(e):
                            logger.debug(f"Skipping duplicate registration from {module_path}.{name}: {e}")
                        else:
                            logger.warning(f"  ⚠️  Failed to import {module_path}.{name}: {e}")

            return count
        except ModuleNotFoundError as e:
            logger.debug(f"Skipping missing discovery category {module_path}: {e}")
            return 0
        except Exception as e:
            logger.warning(f"Could not discover {module_path}: {e}")
            return 0

    def get_discovered_components(self) -> Dict[str, int]:
        """
        Get the cache of discovered components.

        Returns:
            Dictionary mapping category names to component counts
        """
        return self._discovery_cache.copy()

    def reset_cache(self):
        """Reset the discovery cache, forcing re-discovery on next call."""
        self._discovered = False
        self._discovery_cache = {}
        logger.debug("Discovery cache reset")