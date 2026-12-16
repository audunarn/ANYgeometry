"""Content binding for immutable analytic owner results."""
from dataclasses import fields, is_dataclass
from enum import Enum
from collections.abc import Mapping
from uuid import UUID
from fractions import Fraction
import hashlib
import json
import numpy as np


def _exact_primitive(item):
    # Identity tests only: no user code (e.g. a metaclass __eq__) runs here.
    # Every item accepted is one _definition_value returns unchanged (its
    # ``in`` test matches by identity first); anything else takes the
    # unchanged per-item recursion, which applies the original test once.
    kind = type(item)
    return item is None or kind is str or kind is int or kind is float or kind is bool


def definition_value(value):
    # Preserve independent mutable expansions for each public output occurrence.
    return _definition_value(value, None)


def _definition_value(value, memo):
    # Exact primitive types are already their canonical expansion. Avoid
    # NumPy/dataclass/mapping dispatch for the many scalar control coordinates.
    # Subclasses (notably str-backed Enum) retain the original dispatch below.
    if value is None or type(value) in (str, int, float, bool):
        return value
    if type(value) is Fraction:
        return {'fraction': [value.numerator, value.denominator]}
    cached = memo.get(id(value)) if memo is not None else None
    if cached is not None:
        return cached[1]
    if isinstance(value,Fraction):
        return {"rational":[str(value.numerator),str(value.denominator)]}
    if isinstance(value, np.ndarray):
        result = {"array":value.tolist(),"shape":list(value.shape)}
    elif isinstance(value, np.generic):
        return value.item()
    elif is_dataclass(value):
        # Only explicitly marked implementation caches are outside the definition.
        # Equality/representation settings do not weaken analytic content binding.
        result = {"type":type(value).__qualname__,"fields":{
            field.name:_definition_value(getattr(value,field.name), memo) for field in fields(value)
            if field.metadata.get("definition") is not False
            # A field marked ``omit_none`` binds only when set (a forward curve's ``reversal_of``, design section 13):
            # the definition of an object without it is unchanged.
            and not (field.metadata.get("omit_none") and getattr(value, field.name) is None)}}
    elif isinstance(value, Mapping):
        result = {str(key):_definition_value(item, memo) for key,item in value.items()}
    elif isinstance(value, (tuple,list)):
        # Flat runs of exact primitives (control coordinates, knot vectors)
        # are their own expansion: one list copy instead of a call per item.
        if (type(value) is tuple or type(value) is list) and all(_exact_primitive(item) for item in value):
            result = list(value)
        else:
            result = [_definition_value(item, memo) for item in value]
    elif isinstance(value, Enum):
        return value.value
    elif isinstance(value, UUID):
        return str(value)
    else:
        return value
    # Publish only complete expansions, preserving rejection of recursive input.
    if memo is not None:
        memo[id(value)] = (value, result)
    return result


def definition_checksum(value):
    # Checksum serialization exposes no mutable output. Reuse only within this
    # call, retaining inputs to prevent reuse of transient object identities.
    payload=json.dumps(_definition_value(value, {}),sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()
