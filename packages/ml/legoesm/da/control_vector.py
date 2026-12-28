"""Control variable transforms for 4D-Var data assimilation.

Maps bijectively between model state NamedTuples (with Field objects) and
flat 1D JAX arrays that the minimizer operates on. All transforms are
differentiable.
"""

from __future__ import annotations

import copy
from collections import namedtuple
from functools import lru_cache
from math import prod as _prod
from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm.core.field import Field
from legoesm.core.param_overrides import apply_param_overrides

_TINY = float(jnp.finfo(jnp.float32).tiny)  # Smallest normal float32 (~1.18e-38)
# Crossover for the two numerically-stable softplus-inverse branches.  Below it
# log(expm1(x)) is accurate (and expm1 cannot overflow once x is clamped here);
# above it x + log1p(-exp(-x)) is accurate AND avoids the expm1 overflow that
# log(expm1(x)) hits for large x (x > ~88 in float32).  ~20 sits comfortably in
# the accurate range of both forms in float32 and float64.
_SOFTPLUS_INV_CROSSOVER = 20.0


# Fields that are never included in the control vector (boundary conditions).
_STATIC_FIELDS = frozenset({
    "phis", "h_s", "H_bathy", "land_mask",
    "H_bathy_hat", "land_mask_grid", "phis_hat", "u_mask", "v_mask",
})


class ControlEntry(NamedTuple):
    """One entry mapping a state field to a control vector slice."""
    field_name: str
    offset: int
    size: int
    shape: tuple[int, ...]
    transform: str  # "identity", "log", "softplus"
    seam: bool = False  # last column = first one, stored twice (see build_control_spec)


class ControlVectorSpec(NamedTuple):
    """Specification mapping state fields to control vector slices.

    ``wet`` (optional): one boolean array per entry, or None for an unmasked entry.  Where it is
    False (land cells, closed faces) :func:`control_to_state` keeps the template's value and
    :func:`control_to_increment` gives 0, so the control there has no effect and no gradient.
    """
    entries: tuple[ControlEntry, ...]
    total_size: int
    wet: tuple | None = None


def _field_names(state) -> tuple[str, ...]:
    """Get field names from a NamedTuple state."""
    return state._fields


def _is_prognostic(name: str) -> bool:
    """Check if a field name is prognostic (not static)."""
    return name not in _STATIC_FIELDS


def build_control_spec(
    state,
    grid=None,
    fields: tuple[str, ...] | None = None,
    transforms: dict[str, str] | None = None,
    wet_masks: dict | None = None,
) -> ControlVectorSpec:
    """Build control vector specification from a template state.

    Parameters
    ----------
    state : NamedTuple
        Template state (any legoESM state type).
    grid : GridProtocol, optional
        Grid (unused, reserved for future use).
    fields : tuple of str, optional
        Which fields to include. Default: all prognostic non-static fields.
    transforms : dict, optional
        Per-field transforms. Keys are field names, values are
        "identity", "log", or "softplus".
    wet_masks : dict, optional
        Per-field mask (> 0.5 = ocean cell / open face), of the field's shape or of its leading
        (horizontal) axes.  See :class:`ControlVectorSpec`.

    ``u`` of a lat-lon C-grid ocean state holds the periodic face twice, ``u[:, 0]`` and
    ``u[:, -1]``; the first column is the control and is copied to the last one.

    Returns
    -------
    ControlVectorSpec
    """
    if transforms is None:
        transforms = {}

    all_names = _field_names(state)
    if fields is None:
        fields = tuple(n for n in all_names if _is_prognostic(n))

    entries = []
    offset = 0

    for name in fields:
        if name not in all_names:
            raise ValueError(f"Field '{name}' not in state type {type(state).__name__}")
        val = getattr(state, name)

        # Handle dict fields (tracers)
        if isinstance(val, dict):
            for tname in sorted(val.keys()):
                tval = val[tname]
                arr = tval.data if isinstance(tval, Field) else tval
                shape = arr.shape
                size = int(jnp.prod(jnp.array(shape)))
                tfm = transforms.get(f"{name}.{tname}", "identity")
                entries.append(ControlEntry(
                    field_name=f"{name}.{tname}",
                    offset=offset,
                    size=size,
                    shape=shape,
                    transform=tfm,
                ))
                offset += size
        elif val is None:
            continue
        else:
            arr = val.data if isinstance(val, Field) else val
            shape = arr.shape
            size = int(jnp.prod(jnp.array(shape)))
            tfm = transforms.get(name, "identity")
            entries.append(ControlEntry(
                field_name=name,
                offset=offset,
                size=size,
                shape=shape,
                transform=tfm,
                seam=name == "u" and hasattr(state, "u_mask"),
            ))
            offset += size

    wet = None
    if wet_masks is not None:
        unknown = set(wet_masks) - {e.field_name for e in entries}
        if unknown:
            raise ValueError(f"wet_masks given for {sorted(unknown)}, not in the control vector")
        wet = tuple(_expand_mask(wet_masks.get(e.field_name), e) for e in entries)
    return ControlVectorSpec(entries=tuple(entries), total_size=offset, wet=wet)


def _expand_mask(mask, entry: ControlEntry):
    if mask is None:
        return None
    mask = jnp.asarray(mask.data if isinstance(mask, Field) else mask) > 0.5
    if mask.shape != entry.shape[:mask.ndim]:
        raise ValueError(f"wet mask of {entry.field_name} has shape {mask.shape}; expected the "
                         f"leading axes of {entry.shape}")
    return jnp.broadcast_to(mask.reshape(mask.shape + (1,) * (len(entry.shape) - mask.ndim)), entry.shape)


def _entry_masks(spec: ControlVectorSpec) -> tuple:
    return spec.wet if spec.wet is not None else (None,) * len(spec.entries)


def _forward_transform(x: jax.Array, transform: str) -> jax.Array:
    """Apply forward transform (state space -> control space)."""
    if transform == "identity":
        return x
    elif transform == "log":
        return jnp.log(jnp.maximum(x, _TINY))
    elif transform == "softplus":
        # softplus inverse log(exp(x) - 1), branched for numerical stability in
        # BOTH tails.  softplus maps R -> (0, inf), so a state <= 0 (e.g. q == 0)
        # has no finite pre-image; clamp to the smallest normal float so the
        # inverse stays finite AND grad-finite on a degenerate zero state (the
        # clamp is constant there -> zero gradient).
        #   - small x: log(expm1(x)) is accurate near 0, where the legacy
        #     x + log1p(-exp(-x)) is catastrophic (exp(-x) rounds to 1.0 ->
        #     log1p(0) = -inf).
        #   - large x: x + log1p(-exp(-x)) is accurate, where log(expm1(x))
        #     OVERFLOWS (expm1(x) -> inf for x > ~88 in float32).
        # The min/max clamps keep each branch's input in range so the where-
        # masked branch never produces an inf that would poison the gradient.
        x = jnp.maximum(x, _TINY)
        crossover = jnp.asarray(_SOFTPLUS_INV_CROSSOVER, dtype=x.dtype)
        small = jnp.log(jnp.expm1(jnp.minimum(x, crossover)))
        large = x + jnp.log1p(-jnp.exp(-jnp.maximum(x, crossover)))
        return jnp.where(x < crossover, small, large)
    else:
        raise ValueError(f"Unknown transform: {transform}")


def _inverse_transform(x: jax.Array, transform: str) -> jax.Array:
    """Apply inverse transform (control space -> state space)."""
    if transform == "identity":
        return x
    elif transform == "log":
        return jnp.exp(x)
    elif transform == "softplus":
        return jnp.logaddexp(x, 0.0)  # log(1 + exp(x)), numerically stable
    else:
        raise ValueError(f"Unknown transform: {transform}")


def state_to_control(state, spec: ControlVectorSpec) -> jax.Array:
    """Flatten state to 1D control vector. Differentiable."""
    parts = []
    for entry in spec.entries:
        name = entry.field_name
        if "." in name:
            # Tracer: "tracers.q_v"
            parent, child = name.split(".", 1)
            container = getattr(state, parent)
            val = container[child]
        else:
            val = getattr(state, name)
        arr = val.data if isinstance(val, Field) else val
        flat = _forward_transform(arr.ravel(), entry.transform)
        parts.append(flat)
    return jnp.concatenate(parts)


def _acting_controls(raw, entry, wet):
    """Controls of one entry in its shape: the seam column repeats the first one, dry ones are 0.  Before
    the transform, so that a control without effect cannot overflow in exp() and give a NaN gradient."""
    raw = raw.reshape(entry.shape)
    if entry.seam:
        raw = raw.at[:, -1].set(raw[:, 0])
    return raw if wet is None else jnp.where(wet, raw, jnp.zeros((), raw.dtype))


def _keep_dry(arr, wet, template_val):
    if wet is None:
        return arr
    return jnp.where(wet, arr, template_val.data if isinstance(template_val, Field) else template_val)


def control_to_state(x: jax.Array, spec: ControlVectorSpec, template_state):
    """Unflatten 1D control vector to state NamedTuple. Differentiable.

    Static fields (phis, h_s, H_bathy, land_mask) are copied from
    template_state unchanged.
    """
    if x.ndim != 1 or x.shape[0] != spec.total_size:
        raise ValueError(
            f"control vector has shape {tuple(x.shape)}; expected a 1-D array of "
            f"size {spec.total_size}. dynamic_slice silently CLAMPS out-of-range "
            f"offsets, so a wrong-sized control would corrupt the analysis."
        )

    replacements = {}
    tracer_replacements = {}

    for entry, wet in zip(spec.entries, _entry_masks(spec)):
        raw = jax.lax.dynamic_slice(x, (entry.offset,), (entry.size,))
        arr = _inverse_transform(_acting_controls(raw, entry, wet), entry.transform)

        name = entry.field_name
        if "." in name:
            parent, child = name.split(".", 1)
            if parent not in tracer_replacements:
                tracer_replacements[parent] = {}
            # Reconstruct Field with metadata from template
            template_container = getattr(template_state, parent)
            template_val = template_container[child]
            arr = _keep_dry(arr, wet, template_val)
            if isinstance(template_val, Field):
                tracer_replacements[parent][child] = template_val.replace(data=arr)
            else:
                tracer_replacements[parent][child] = arr
        else:
            template_val = getattr(template_state, name)
            arr = _keep_dry(arr, wet, template_val)
            if isinstance(template_val, Field):
                replacements[name] = template_val.replace(data=arr)
            else:
                replacements[name] = arr

    # Build tracer dicts
    for parent, children in tracer_replacements.items():
        template_container = getattr(template_state, parent)
        new_container = dict(template_container)
        new_container.update(children)
        replacements[parent] = new_container

    return template_state._replace(**replacements)


def control_to_increment(dx: jax.Array, spec: ControlVectorSpec, template_state):
    """Unflatten a control-space increment into a state-shaped increment.

    Returns a state where each field contains the increment values.
    Static fields are set to zero.
    """
    if dx.ndim != 1 or dx.shape[0] != spec.total_size:
        raise ValueError(
            f"control increment has shape {tuple(dx.shape)}; expected a 1-D "
            f"array of size {spec.total_size}. dynamic_slice silently CLAMPS "
            f"out-of-range offsets, so a wrong-sized increment would corrupt the "
            f"analysis."
        )

    # Build a zero state for the increment
    zero_state = jax.tree.map(lambda leaf: jnp.zeros_like(leaf), template_state)

    replacements = {}
    tracer_replacements = {}

    for entry, wet in zip(spec.entries, _entry_masks(spec)):
        raw = jax.lax.dynamic_slice(dx, (entry.offset,), (entry.size,))
        arr = _acting_controls(raw, entry, wet)

        name = entry.field_name
        if "." in name:
            parent, child = name.split(".", 1)
            if parent not in tracer_replacements:
                tracer_replacements[parent] = {}
            template_container = getattr(zero_state, parent)
            template_val = template_container[child]
            if isinstance(template_val, Field):
                tracer_replacements[parent][child] = template_val.replace(data=arr)
            else:
                tracer_replacements[parent][child] = arr
        else:
            template_val = getattr(zero_state, name)
            if isinstance(template_val, Field):
                replacements[name] = template_val.replace(data=arr)
            else:
                replacements[name] = arr

    for parent, children in tracer_replacements.items():
        template_container = getattr(zero_state, parent)
        new_container = dict(template_container)
        new_container.update(children)
        replacements[parent] = new_container

    return zero_state._replace(**replacements)


# ---------------------------------------------------------------------------
# Joint state + parameter control (state augmentation)
# ---------------------------------------------------------------------------
#
# Uncertain model parameters become one more field of the state, ``params``, a dict of
# arrays.  Everything that takes a state then estimates both: name ``"params"`` in
# ``build_control_spec(..., fields=...)`` and give the prior of a parameter through its
# transform (``{"params.K_v": "log"}`` keeps it positive) and its entry of B.

@lru_cache(maxsize=None)
def _augmented_type(state_type):
    cls = namedtuple(f"{state_type.__name__}WithParams", (*state_type._fields, "params"))
    cls.state_type = state_type
    return cls


def augment_state(state, params: dict):
    """``state`` with the extra field ``params`` = {name: array}; every other field is unchanged."""
    return _augmented_type(type(state))(*state, {k: jnp.asarray(v) for k, v in params.items()})


def split_state(augmented):
    """``(state, params)`` of an :func:`augment_state` result."""
    return augmented.state_type(*augmented[:-1]), augmented.params


class ParamModel:
    """``model`` stepping an augmented state: the ``model.config`` fields named in ``params`` are
    read from the state (traced, so differentiable), and the parameters persist, d(params)/dt = 0.

    ``fields`` lists what may be estimated: config fields that the step reads from ``model.config``
    every time and that nothing copied at construction (such a copy, e.g. gravity inside a mixing
    scheme, would keep the old value unnoticed).  The default holds for the lat-lon / tripolar and
    MPAS oceans: background vertical diffusivity and viscosity.  A configuration can still ignore a
    listed field; :func:`legoesm.da.cost_function.assert_params_active` raises on that.

    ponytail: top-level config fields only; add dotted paths when a nested closure parameter is estimated.
    """

    def __init__(self, model, fields: tuple[str, ...] = ("K_v", "A_v")):
        self.model, self.fields = model, fields

    def step(self, augmented, dt):
        state, params = split_state(augmented)
        if not set(params) <= set(self.fields):
            raise ValueError(f"parameters {sorted(set(params) - set(self.fields))} are not among the "
                             f"config fields this model may take from the state: {self.fields}")
        # A new clone per trace: the models jit their step with ``self`` static.
        model = copy.copy(self.model)
        model.config = apply_param_overrides(self.model.config, params)
        return augment_state(model.step(state, dt), params)


# ---------------------------------------------------------------------------
# Forcing control vector (for boundary / surface-flux inversion)
# ---------------------------------------------------------------------------
#
# Unlike the state control vector (which maps the INITIAL state to a flat array),
# the forcing control vector maps a TIME-VARYING surface forcing — one slice per
# model step — to a flat array, so a 4D-Var solve can recover a time-resolved
# boundary forcing (wind stress, heat flux, SST, ...) from state observations.

class ForcingControlEntry(NamedTuple):
    """One entry mapping a time-varying forcing field to a control-vector slice."""
    field_name: str
    offset: int
    size: int                      # n_window * prod(field_shape)
    field_shape: tuple[int, ...]   # per-step shape (NO leading time axis)
    n_window: int
    transform: str                 # "identity", "log", "softplus"


class ForcingControlSpec(NamedTuple):
    """Specification mapping time-varying forcing fields to a control vector.

    Each controlled forcing leaf is resolved over the assimilation window as a
    ``(n_window, *field_shape)`` array.
    """
    entries: tuple[ForcingControlEntry, ...]
    total_size: int
    n_window: int


def _forcing_leaf_array(val):
    return val.data if isinstance(val, Field) else val


def build_forcing_control_spec(
    template_forcing,
    n_window: int,
    fields: tuple[str, ...] | None = None,
    transforms: dict[str, str] | None = None,
) -> ForcingControlSpec:
    """Build a time-varying forcing control spec from a template forcing pytree.

    Parameters
    ----------
    template_forcing : NamedTuple
        One forcing instance (per-step shapes); leaves may be Field or raw array.
    n_window : int
        Number of forcing slices (= number of model steps in the window).
    fields : tuple of str, optional
        Which forcing leaves to invert. Default: all non-None array/Field leaves.
    transforms : dict, optional
        Per-field transform ("identity"/"log"/"softplus").
    """
    if n_window <= 0:
        raise ValueError(f"n_window must be positive, got {n_window}")
    if not hasattr(template_forcing, "_fields"):
        raise ValueError(
            "template_forcing must be a NamedTuple-like forcing with _fields"
        )
    if transforms is None:
        transforms = {}

    all_names = template_forcing._fields
    if fields is None:
        fields = tuple(
            n for n in all_names
            if getattr(template_forcing, n) is not None
            and hasattr(_forcing_leaf_array(getattr(template_forcing, n)), "shape")
        )

    entries = []
    offset = 0
    for name in fields:
        if name not in all_names:
            raise ValueError(
                f"Forcing field '{name}' not in {type(template_forcing).__name__}"
            )
        arr = _forcing_leaf_array(getattr(template_forcing, name))
        if not hasattr(arr, "shape"):
            raise ValueError(f"Forcing field '{name}' is not an array/Field")
        field_shape = tuple(arr.shape)
        size = n_window * _prod(field_shape)  # _prod(()) == 1 for scalar leaves
        entries.append(ForcingControlEntry(
            field_name=name, offset=offset, size=size,
            field_shape=field_shape, n_window=n_window,
            transform=transforms.get(name, "identity"),
        ))
        offset += size

    return ForcingControlSpec(
        entries=tuple(entries), total_size=offset, n_window=n_window
    )


def control_to_forcing_series(x: jax.Array, spec: ForcingControlSpec) -> dict:
    """Unflatten a forcing control vector to ``{field_name: (n_window, *shape)}``.

    Differentiable. Use :func:`apply_forcing_slice` to materialise the forcing at
    a given step.
    """
    x = jnp.asarray(x)
    if x.ndim != 1 or x.shape[0] != spec.total_size:
        raise ValueError(
            f"forcing control vector has shape {tuple(x.shape)}; expected a 1-D "
            f"array of size {spec.total_size}"
        )
    series = {}
    for entry in spec.entries:
        raw = jax.lax.dynamic_slice(x, (entry.offset,), (entry.size,))
        arr = _inverse_transform(
            raw.reshape((entry.n_window, *entry.field_shape)), entry.transform
        )
        series[entry.field_name] = arr
    return series


def forcing_series_to_control(series: dict, spec: ForcingControlSpec) -> jax.Array:
    """Flatten ``{field_name: (n_window, *shape)}`` to a control vector.

    Differentiable inverse of :func:`control_to_forcing_series`; use to seed the
    background control from a known/first-guess forcing series.
    """
    parts = []
    for entry in spec.entries:
        if entry.field_name not in series:
            raise ValueError(f"forcing series missing field '{entry.field_name}'")
        arr = jnp.asarray(series[entry.field_name])
        expected = (entry.n_window, *entry.field_shape)
        if tuple(arr.shape) != expected:
            raise ValueError(
                f"forcing series '{entry.field_name}' has shape {tuple(arr.shape)}; "
                f"expected {expected} = (n_window, *field_shape) — a same-size but "
                f"wrong-axis array would silently scramble time/space."
            )
        parts.append(_forward_transform(jnp.reshape(arr, (-1,)), entry.transform))
    return jnp.concatenate(parts)


def apply_forcing_slice(template_forcing, series: dict, i):
    """Build the forcing at step ``i`` from a forcing series dict.

    Controlled leaves are taken from ``series[name][i]`` (Field-aware); every
    other leaf is inherited unchanged from ``template_forcing``.  ``i`` may be a
    traced index (dynamic gather along the leading time axis).
    """
    replacements = {}
    for name, arr_t in series.items():
        sliced = arr_t[i]
        template_val = getattr(template_forcing, name)
        if isinstance(template_val, Field):
            replacements[name] = template_val.replace(data=sliced)
        else:
            replacements[name] = sliced
    return template_forcing._replace(**replacements)
