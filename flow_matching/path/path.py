# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import sys
from abc import ABC, abstractmethod
from typing import Any, Dict, Generic, Tuple, TypeVar

import torch
from torch import Tensor

from flow_matching.path.path_sample import DiscretePathSample, PathSample
from flow_matching.path.scheduler.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    VPScheduler,
)

PathSampleT = TypeVar("PathSampleT", PathSample, DiscretePathSample)

_COMPILER_IS_COMPILING = getattr(getattr(torch, "compiler", None), "is_compiling", None)


def _is_compiling() -> bool:
    """Return True when executing inside a ``torch.compile`` trace."""
    if _COMPILER_IS_COMPILING is not None:
        return bool(_COMPILER_IS_COMPILING())
    if "torch._dynamo" not in sys.modules:
        return False
    return bool(torch._dynamo.is_compiling())


def _guard_or_false(cond: Any) -> bool:
    """Evaluate a boolean or backed SymBool via a branch (traceable on PyTorch 2.1+)."""
    return True if cond else False


def _align_sample_axes(x: Tensor, y: Tensor) -> Tuple[Tensor, Tensor]:
    """Align event axes of batched sample endpoints (both have verified batch axis 0)."""
    while x.ndim < y.ndim:
        x = x.unsqueeze(1)
    while y.ndim < x.ndim:
        y = y.unsqueeze(1)
    return x, y


_ReprFieldSpec = Tuple[Tuple[type, Tuple[Tuple[str, str], ...]], ...]

# Exact built-in schedulers whose numeric settings a path ``__repr__`` prints,
# as (class, ((label, stored attribute), ...)) pairs scanned by identity.
_SCHEDULER_REPR_FIELDS: _ReprFieldSpec = (
    (CondOTScheduler, ()),
    (CosineScheduler, ()),
    (LinearVPScheduler, ()),
    (PolynomialConvexScheduler, (("n", "n"),)),
    (VPScheduler, (("beta_min", "beta_min"), ("beta_max", "beta_max"))),
)
_DYNAMIC_ATTR = object()
_MISSING_ATTR = object()
# C-level getters of ``type``: they bypass metaclass ``__getattribute__`` and
# metaclass descriptors (such as a ``__name__`` property).
_MRO_GET = type.__dict__["__mro__"].__get__
_TYPE_DICT_GET = type.__dict__["__dict__"].__get__
_TYPE_NAME_GET = type.__dict__["__name__"].__get__
_GETSET_DESCRIPTOR = type(type.__dict__["__dict__"])


def _lookup_type_attr(cls: type, name: str) -> Any:
    """Look up ``name`` along ``cls.__mro__`` via raw class dicts without calling metaclass hooks."""
    for base in _MRO_GET(cls):
        base_dict = _TYPE_DICT_GET(base)
        if name in base_dict:
            return base_dict[name]
    return _MISSING_ATTR


def _static_instance_dict(obj: object) -> Any:
    """Return the instance ``__dict__`` through its C-level descriptor, or ``None``.

    A ``__dict__`` that a class overrides (for example with a property) is skipped,
    so no user code runs.
    """
    for base in _MRO_GET(type(obj)):
        descr = _TYPE_DICT_GET(base).get("__dict__")
        if type(descr) is _GETSET_DESCRIPTOR:
            try:
                return descr.__get__(obj)
            except TypeError:  # a getset of another type stored as ``__dict__``
                continue
    return None


def _static_raw_attr(obj: object, name: str) -> Any:
    """Look up ``name`` in instance ``__dict__`` or class MRO without descriptors or metaclass hooks.

    For a ``torch.nn.Module`` it then reads ``_parameters``, ``_buffers`` and
    ``_modules`` (in ``Module.__getattr__`` order), where modules keep such attributes.
    """
    raw_dict = _static_instance_dict(obj)
    inst_dict: Dict[str, Any] = raw_dict if type(raw_dict) is dict else {}
    if name in inst_dict:
        return inst_dict[name]
    val = _lookup_type_attr(type(obj), name)
    if val is not _MISSING_ATTR:
        return val
    if any(base is torch.nn.Module for base in _MRO_GET(type(obj))):
        for store_name in ("_parameters", "_buffers", "_modules"):
            store: Any = inst_dict.get(store_name)
            if any(base is dict for base in _MRO_GET(type(store))):
                if dict.__contains__(store, name):
                    return dict.__getitem__(store, name)
    return None


def _static_type_name(obj: object) -> str:
    """Return the class name of ``obj`` as a plain ``str`` without metaclass hooks."""
    return str.__str__(_TYPE_NAME_GET(type(obj)))


def _static_attr(obj: object, name: str) -> Any:
    """Read ``obj.name`` without running properties, descriptors, ``__getattr__``/``__getattribute__``, or metaclass hooks.

    Returns ``None`` when the attribute is unset and a marker when the class defines
    ``name`` as a descriptor (such as a property), whose value is not computed.
    """
    cls_val = _lookup_type_attr(type(obj), name)
    if (
        cls_val is not _MISSING_ATTR
        and _lookup_type_attr(type(cls_val), "__get__") is not _MISSING_ATTR
    ):
        return _DYNAMIC_ATTR
    return _static_raw_attr(obj, name)


def _static_repr(value: Any, fields: _ReprFieldSpec) -> str:
    """Summarize ``value`` for a path ``__repr__`` without running any of its code.

    Exact types in ``fields`` print as ``Name(label=number, ...)`` with their plain
    ``int``/``float`` settings; every other object prints as its type name. No
    ``__repr__``, property, ``__getattr__``/``__getattribute__``, overridden
    ``__dict__``, or metaclass hook (``__hash__``, ``__eq__``, ``__name__``) runs.
    """
    if value is None:
        return "None"
    if value is _DYNAMIC_ATTR:
        return "<property>"
    val_type = type(value)
    name = _static_type_name(value)
    spec = None
    for cls, keys in fields:
        if val_type is cls:
            spec = keys
            break
    if spec is None:
        return name
    parts = []
    for label, attr in spec:
        number = _static_raw_attr(value, attr)
        if type(number) is not int and type(number) is not float:
            return name
        parts.append(f"{label}={number!r}")
    return f"{name}({', '.join(parts)})"


class ProbPath(ABC, Generic[PathSampleT]):
    r"""Abstract class, representing a probability path.

    A probability path transforms the distribution :math:`p(X_0)` into :math:`p(X_1)` over :math:`t=0\rightarrow 1`.

    The ``ProbPath`` class is designed to support model training in the flow matching framework. It supports two key functionalities: (1) sampling the conditional probability path and (2) conversion between various training objectives.
    Here is a high-level example

    .. code-block:: python

        # Instantiate a probability path (e.g., AffineProbPath(CondOTScheduler()))
        my_path = AffineProbPath(scheduler=CondOTScheduler())

        for x_0, x_1 in dataset:
            # Sets t to random per-sample times in [0, 1]
            t = torch.rand(x_1.shape[0], device=x_1.device, dtype=x_1.dtype)

            # Samples the conditional path X_t ~ p_t(X_t|X_0,X_1)
            path_sample = my_path.sample(x_0=x_0, x_1=x_1, t=t)

            # Optimizes the model. The loss function varies, depending on model and path.
            loss(my_model(path_sample.x_t, path_sample.t), path_sample).backward()

    """

    @abstractmethod
    def sample(self, x_0: Tensor, x_1: Tensor, t: Tensor) -> PathSampleT:
        r"""Sample from an abstract probability path:

        | given :math:`(X_0,X_1) \sim \pi(X_0,X_1)`.
        | returns :math:`X_0, X_1, X_t \sim p_t(X_t)`, and a conditional target :math:`Y`, all objects are under ``PathSample`` or ``DiscretePathSample``.

        Args:
            x_0 (Tensor): source data point, shape (batch_size, ...).
            x_1 (Tensor): target data point, shape (batch_size, ...).
            t (Tensor): times in [0,1], shape (batch_size).

        Returns:
            PathSampleT: a conditional sample.
        """

    def assert_sample_shape(self, x_0: Tensor, x_1: Tensor, t: Tensor) -> None:
        """Validate batch dimensions of ``x_0``, ``x_1``, and ``t``.

        Args:
            x_0 (Tensor): Source data tensor with shape ``(batch_size, ...)``.
            x_1 (Tensor): Target data tensor with shape ``(batch_size, ...)``.
            t (Tensor): 1-D time tensor with shape ``(batch_size,)``.

        Raises:
            AssertionError: If ``t`` is not 1-D, either endpoint is 0-D, or
                the leading batch sizes do not match.
        """
        if t.ndim != 1:
            raise AssertionError(
                f"The time vector t must have shape [batch_size]. Got {t.shape}."
            )
        if x_0.ndim < 1 or x_1.ndim < 1:
            raise AssertionError(
                f"x_0 and x_1 must have a batch dimension. Got shapes {tuple(x_0.shape)} and {tuple(x_1.shape)}."
            )
        if not (t.shape[0] == x_0.shape[0] == x_1.shape[0]):
            raise AssertionError(
                f"Leading batch sizes of x_0, x_1, and t must match. "
                f"Got x_0={x_0.shape[0]}, x_1={x_1.shape[0]}, t={t.shape[0]}."
            )
