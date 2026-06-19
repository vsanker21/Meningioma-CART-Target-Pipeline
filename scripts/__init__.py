"""
CAR-T Target Discovery Pipeline
"""

import importlib.abc
import importlib.util
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

__version__ = "1.0.0"

_SCRIPTS_DIR = Path(__file__).parent
_NUMERIC_SCRIPT_PATTERN = re.compile(r"^\d+_.*\.py$")
_ALIAS_TO_FILE: Dict[str, str] = {}
_FILE_TO_ALIASES: Dict[str, List[str]] = defaultdict(list)
_LOADED_MODULES: Dict[str, object] = {}


def _make_sanitized_alias(stem: str) -> str:
    """Create a valid Python identifier alias for a numeric-prefixed script stem."""
    parts = stem.split("_", 1)
    prefix = parts[0]
    remainder = parts[1] if len(parts) > 1 else ""
    alias = f"module{prefix.zfill(2)}"
    if remainder:
        alias = f"{alias}_{remainder}"
    return alias


def _finalize_module_registration(module, file_name: str):
    """Register loaded module under all known aliases."""
    for registered_alias in _FILE_TO_ALIASES[file_name]:
        globals()[registered_alias] = module
        sys.modules[f"{__name__}.{registered_alias}"] = module
        _LOADED_MODULES[registered_alias] = module


def _register_aliases():
    """Discover numeric-prefixed scripts and register their import aliases."""
    for script_path in _SCRIPTS_DIR.iterdir():
        if not script_path.is_file():
            continue
        if not _NUMERIC_SCRIPT_PATTERN.match(script_path.name):
            continue

        stem = script_path.stem
        file_name = script_path.name

        sanitized_alias = _make_sanitized_alias(stem)
        short_alias = sanitized_alias.split("_", 1)[0]
        legacy_alias = f"_{stem}"

        candidate_aliases: List[str] = []
        for alias in (sanitized_alias, short_alias, legacy_alias):
            existing = _ALIAS_TO_FILE.get(alias)
            if existing is not None and existing != file_name:
                continue
            if alias not in _ALIAS_TO_FILE:
                _ALIAS_TO_FILE[alias] = file_name
            if alias not in candidate_aliases:
                candidate_aliases.append(alias)

        for alias in candidate_aliases:
            if alias not in _FILE_TO_ALIASES[file_name]:
                _FILE_TO_ALIASES[file_name].append(alias)


class _NumericScriptLoader(importlib.abc.Loader):
    """Loader that executes numeric-prefixed scripts and registers their aliases."""

    def __init__(self, wrapped_loader, file_name: str, fullname: str):
        self._wrapped_loader = wrapped_loader
        self._file_name = file_name
        self._fullname = fullname

    def create_module(self, spec):
        if hasattr(self._wrapped_loader, "create_module"):
            return self._wrapped_loader.create_module(spec)
        return None

    def exec_module(self, module):
        if hasattr(self._wrapped_loader, "exec_module"):
            self._wrapped_loader.exec_module(module)
        else:
            # Fallback for legacy loaders implementing get_code
            code = self._wrapped_loader.get_code(self._fullname)
            exec(code, module.__dict__)

        _finalize_module_registration(module, self._file_name)


class _NumericScriptFinder(importlib.abc.MetaPathFinder):
    """Finder that knows how to locate numeric-prefixed script aliases."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(f"{__name__}."):
            return None

        alias = fullname[len(__name__) + 1 :]
        if not alias:
            return None

        if not _ALIAS_TO_FILE:
            _register_aliases()

        file_name = _ALIAS_TO_FILE.get(alias)
        if file_name is None:
            return None

        module_path = _SCRIPTS_DIR / file_name
        spec = importlib.util.spec_from_file_location(fullname, module_path)
        if spec is None or spec.loader is None:
            return None

        spec.loader = _NumericScriptLoader(spec.loader, file_name, fullname)
        return spec


def _ensure_meta_path_finder():
    """Install the numeric script finder once per interpreter session."""
    finder_present = any(isinstance(finder, _NumericScriptFinder) for finder in sys.meta_path)
    if not finder_present:
        sys.meta_path.insert(0, _NumericScriptFinder())


def _load_prefixed_module(alias: str):
    """Load a module whose source file starts with a numeric prefix."""
    if alias in _LOADED_MODULES:
        return _LOADED_MODULES[alias]

    if alias not in _ALIAS_TO_FILE:
        raise AttributeError(f"module {alias!r} is not registered in {__name__}")

    fullname = f"{__name__}.{alias}"
    module = importlib.import_module(fullname)
    return module


def __getattr__(name: str):
    if not _ALIAS_TO_FILE:
        _register_aliases()

    if name in _LOADED_MODULES:
        return _LOADED_MODULES[name]

    if name in _ALIAS_TO_FILE:
        return _load_prefixed_module(name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    if not _ALIAS_TO_FILE:
        _register_aliases()
    return sorted({*globals().keys(), *_ALIAS_TO_FILE.keys()})


_register_aliases()
_ensure_meta_path_finder()

__all__ = ["__version__", *_ALIAS_TO_FILE.keys()]


