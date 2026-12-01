"""Quant-config helpers shared by quantize.py and quantize_layerwise.py.

quantize.py is a flat script that runs on import, so anything another entry
point needs lives here instead.
"""

import copy


def _base_quantizer_attrs(base_qcfg, pattern):
    """Return the preset's attrs for ``pattern`` from either quant_cfg layout."""
    quant_cfg = base_qcfg["quant_cfg"]
    if not isinstance(quant_cfg, list):
        return copy.deepcopy(quant_cfg[pattern])
    for entry in reversed(quant_cfg):
        if entry.get("quantizer_name") == pattern and "cfg" in entry:
            attrs = copy.deepcopy(entry["cfg"])
            if "enable" in entry:
                attrs["enable"] = entry["enable"]
            return attrs
    raise KeyError(f"{pattern} not found in base quant_cfg")


def expand_enable_overrides(base_qcfg, overrides):
    """Expand bare ``{"enable": True}`` re-enables into full preset attrs.

    Adapters such as MiMo-V2.5 and MiniMax-M3 disable every weight/input
    quantizer and then re-enable a subset. In the dict layout an assignment
    replaces the whole entry, so a bare enable would lose num_bits and
    block_sizes. Expanding is harmless in the list layout too.
    """
    expanded = {}
    for pattern, override in overrides.items():
        if override == {"enable": True}:
            if pattern.endswith("weight_quantizer"):
                override = _base_quantizer_attrs(base_qcfg, "*weight_quantizer")
                override["enable"] = True
            elif pattern.endswith("input_quantizer"):
                override = _base_quantizer_attrs(base_qcfg, "*input_quantizer")
                override["enable"] = True
        expanded[pattern] = override
    return expanded


def apply_quant_overrides(qcfg, overrides):
    """Apply ``{pattern: attrs}`` overrides to either quant_cfg layout.

    ModelOpt 0.44 changed quant_cfg from a pattern-keyed dict into an ordered
    list of QuantizerCfgEntry where later entries win, so appending reproduces
    the precedence the old dict assignment had.
    """
    quant_cfg = qcfg["quant_cfg"]
    if not isinstance(quant_cfg, list):
        for pattern, attrs in overrides.items():
            quant_cfg[pattern] = attrs
        return

    for pattern, attrs in overrides.items():
        attrs = dict(attrs)
        entry = {"quantizer_name": pattern}
        if "enable" in attrs:
            entry["enable"] = attrs.pop("enable")
        if attrs:
            entry["cfg"] = attrs
        quant_cfg.append(entry)
