"""HouseCorr3D methods on top of o3b's method registry.

The registry plumbing (``Method``, ``MethodConfig``, ``register_method``,
``build_method``) lives in :mod:`o3b.method.method` — ``o3b`` ships no concrete
methods and imports nothing from here.  This module re-exports it so the
existing ``from housecorr3dv2.method.method import ...`` imports keep working,
and declares where each HouseCorr3D method class lives.

``o3b`` finds those classes through the ``o3b.methods`` entry points in this
package's ``pyproject.toml``.  The ``register_method_module`` calls below cover
the case where the entry-point metadata is stale (an editable install that has
not been re-installed since a method was added) but this module is imported
anyway.
"""

from __future__ import annotations

from o3b.method.method import (  # noqa: F401  (re-exported)
    Method,
    MethodConfig,
    build_method,
    register_method,
    register_method_module,
)

# Keep in sync with [project.entry-points."o3b.methods"] in pyproject.toml.
_CLASS_TO_MODULE: dict[str, str] = {
    "DefaultMethod":        "housecorr3dv2.method.default.method",
    "FunctionalMapsMethod": "housecorr3dv2.method.functional_maps.method",
    "GeCoMethod":           "housecorr3dv2.method.geco.method",
    "MagicPonyMethod":      "housecorr3dv2.method.magicpony.method",
    "MorpheusMethod":       "housecorr3dv2.method.morpheus.method",
    "MRF3DTopoMethod":      "housecorr3dv2.method.mrf3dtopo.method",
}

for _name, _module in _CLASS_TO_MODULE.items():
    register_method_module(_name, _module)
