"""A compile of its own for calls whose sizes the trace of another one ruled out.

Helion binds every size of a ``static_shapes=False`` kernel to one compile, but tracing it
may settle a size from the example: torch asks ``size == 1`` (is the tensor contiguous,
does it broadcast?) or ``a == b``, or takes ``int(size)``. The ``ShapeEnv`` then replaces
the size, by a number or by another size, and records a guard that Helion doesn't act on.
The compile is only right for calls where the replacement holds. A branch on a size in a
function the kernel calls is settled the same way, also without a replacement
(``n > 2``), and so is a ``torch._check`` of the kernel's device code (``m <= n``), whose
guard torch files under Helion's frames. Torch's own checks count by their replacements
only: where the example's answer was no, they took the general path.

``Kernel.bind`` finds such a compile by Helion's key. If the call's sizes contradict it, the
call gets a variant: one made earlier that agrees with them, else a new trace. Variants
live on the bound kernel that Helion's key finds, so ``Kernel.reset`` drops them too. The
dispatch cache holds exact shapes, so a repeated shape doesn't come here. A
bound kernel called by hand with sizes that its trace ruled out refuses them.

A ``:`` slice of a runtime size has a symbol of its own, with a power of two as example. An
op that needs it as a number (``torch.take_along_dim``) fixes it to that power, which is
wrong for every other size: such a call is refused."""

from __future__ import annotations

import dataclasses
import functools
import os
import traceback
import types
from typing import TYPE_CHECKING

import helion
import sympy
import torch

from .mlir.support import UnsupportedOperationError

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

    Reader = Callable[[object], object]

_LIBRARIES = (
    os.path.dirname(torch.__file__) + os.sep,
    os.path.dirname(helion.__file__) + os.sep,
    os.path.dirname(os.path.dirname(__file__)) + os.sep,
)


def _is_branch(guard: object) -> bool:
    """Whether a guard comes from a function the kernel calls, not from a library."""
    frame = guard.sloc.framework_loc  # type: ignore[attr-defined]
    return isinstance(frame, traceback.FrameSummary) and not frame.filename.startswith(
        _LIBRARIES
    )


def _parts(
    fake: object, name: str, read: Reader
) -> Iterator[tuple[str, Reader, object]]:
    """The tensors and ints in an argument's fake value: what each is called, and how to
    read the real one from the arguments. Helion keeps the argument's structure."""
    if isinstance(fake, (torch.Tensor, torch.SymInt)):
        yield name, read, fake
    elif isinstance(fake, dict):
        for key, value in fake.items():
            yield from _parts(
                value, f"{name}[{key!r}]", lambda args, key=key: read(args)[key]
            )
    elif isinstance(fake, (list, tuple)):
        for index, value in enumerate(fake):
            yield from _parts(
                value, f"{name}[{index}]", lambda args, index=index: read(args)[index]
            )
    elif isinstance(fake, types.FunctionType):
        for index, cell in enumerate(fake.__closure__ or ()):
            yield from _parts(
                cell.cell_contents,
                f"{name}'s {fake.__code__.co_freevars[index]}",
                lambda args, index=index: read(args).__closure__[index].cell_contents,
            )
    elif dataclasses.is_dataclass(fake) and not isinstance(fake, type):
        for field in dataclasses.fields(fake):
            yield from _parts(
                getattr(fake, field.name),
                f"{name}.{field.name}",
                lambda args, field=field.name: getattr(read(args), field),
            )


def _symbols(
    bound: BoundKernel,
) -> Iterator[tuple[bool | None, str, sympy.Symbol, Reader]]:
    """The symbols that the trace began with: whether it is a tensor's size (``None``:
    an int argument; ``False``: a stride), its name, the symbol, how to read its value
    from the arguments."""
    parameters = bound.kernel.signature.parameters.values()
    for index, (parameter, fake) in enumerate(
        zip(parameters, bound.fake_args, strict=True)
    ):

        def argument(
            args: Sequence[object],
            index: int = index,
            default: object = parameter.default,
        ) -> object:
            return args[index] if index < len(args) else default

        for name, read, value in _parts(fake, parameter.name, argument):
            if isinstance(value, torch.SymInt):
                found = [(None, name, value, read)]
            else:
                found = [
                    (
                        True,
                        f"{name}.size({dim})",
                        size,
                        lambda args, read=read, dim=dim: read(args).size(dim),
                    )
                    for dim, size in enumerate(value.size())
                ] + [
                    (
                        False,
                        f"{name}.stride({dim})",
                        stride,
                        lambda args, read=read, dim=dim: read(args).stride(dim),
                    )
                    for dim, stride in enumerate(value.stride())
                ]
            for is_size, what, size, reader in found:
                # Without the replacements, which ``node.expr`` applies.
                if isinstance(size, torch.SymInt) and size.node._expr.is_Symbol:
                    yield is_size, what, size.node._expr, reader


class AssumedSizes:
    """What the trace of one bound kernel assumes of the sizes of a call."""

    def __init__(self, bound: BoundKernel) -> None:
        self.variants: list[BoundKernel] = []
        self._env = bound.env
        self._symbols = list(_symbols(bound))
        self._seen = (-1, -1)
        self._conditions: list[tuple[str, Reader, int | Reader]] = []

    def conditions(self) -> list[tuple[str, Reader, int | Reader]]:
        """What must hold for a call: ``(what, how to read it, value)``."""
        # Lowering reads sizes too, and may settle more of them.
        shape_env = self._env.shape_env
        seen = len(shape_env.replacements), len(shape_env.guards)
        if seen != self._seen:
            self._conditions = self._collect()
            self._seen = seen
        return self._conditions

    def source(self, read: object) -> str | None:
        """What ``read`` (a condition's value) reads, if it reads an argument's size,
        stride or int as is: ``x.size(0)``."""
        return next(
            (what for _, what, _, other in self._symbols if other is read), None
        )

    def violated(self, args: Sequence[object]) -> str | None:
        """The first condition that doesn't hold for ``args``."""
        for what, read, expected in self.conditions():
            value = expected if isinstance(expected, int) else expected(args)
            if (actual := read(args)) != value:
                return f"{what} is {value}, not {actual}"
        return None

    def _collect(self) -> list[tuple[str, Reader, int | Reader]]:
        replace = self._env.shape_env.replace
        readers = {symbol: read for _, _, symbol, read in reversed(self._symbols)}

        def evaluated(expr: sympy.Basic, kind: type) -> Reader:
            symbols = list(expr.free_symbols)
            reads = [readers[symbol] for symbol in symbols]

            @functools.lru_cache(maxsize=1024)
            def result(*values: int) -> object:
                numbers = map(sympy.Integer, values)
                return kind(expr.xreplace(dict(zip(symbols, numbers, strict=True))))

            return lambda args: result(*[read(args) for read in reads])

        def value(expr: sympy.Expr) -> int | Reader | None:
            """``None``: not known from the arguments."""
            if expr.is_Integer:
                return int(expr)
            if expr in readers:
                return readers[expr]
            if not expr.free_symbols <= readers.keys():
                return None
            return evaluated(expr, int)

        conditions = []
        for is_size, what, symbol, read in self._symbols:
            expected = value(replace(symbol))
            if expected is None or expected is read:
                continue
            # An int argument the trace equated to another (``torch._check(m ==
            # rows)``); one fixed to a number keeps Helion's behaviour.
            if is_size or (is_size is None and callable(expected)):
                conditions.append((what, read, expected))
        for info in self._env.block_sizes:
            if info.reduction and isinstance(info.size, torch.SymInt):
                fixed = replace(info.var.node.expr)
                size = value(replace(info.size.node.expr))
                if fixed.is_Integer and callable(size):
                    conditions.append(("the size of a slice", size, int(fixed)))
        names = {symbol: sympy.Symbol(what) for _, what, symbol, _ in self._symbols}
        sizes = {symbol for is_size, _, symbol, _ in self._symbols if is_size}
        checks = [
            guard.expr for guard in self._env.shape_env.guards if _is_branch(guard)
        ]
        for check in self._env.__dict__.get("_helion_mlir_checks", ()):
            if (check := replace(check)) is not sympy.true:  # not a tie (replaced)
                checks.append(check)
        for expr in dict.fromkeys(checks):
            symbols = expr.free_symbols
            if symbols & sizes and symbols <= readers.keys():
                holds = evaluated(expr, bool)
                conditions.append((str(expr.xreplace(names)), holds, True))
        return conditions


def assumed_sizes(bound: BoundKernel) -> AssumedSizes:
    sizes = bound.__dict__.get("_helion_mlir_assumed_sizes")
    if sizes is None:
        sizes = bound._helion_mlir_assumed_sizes = AssumedSizes(bound)
    return sizes


def _takes_any_size(bound: BoundKernel) -> bool:
    """Whether no call can contradict ``bound``: static shapes, reference mode, or a
    compile whose trace assumes nothing. Kept for that compile, as only lowering adds to
    what a trace assumes."""
    run = bound._run
    if run is not None and bound.__dict__.get("_helion_mlir_any_size") is run:
        return True
    result = (
        bound.kernel.settings.static_shapes
        or bound.host_function is None
        or not assumed_sizes(bound).conditions()
    )
    if result and run is not None:
        bound._helion_mlir_any_size = run
    return result


def find_variant(bound: BoundKernel, args: Sequence[object]) -> BoundKernel | None:
    """``bound``, or the variant of it that is right for ``args`` if there is one."""
    if _takes_any_size(bound):
        return bound
    sizes = assumed_sizes(bound)
    if sizes.violated(args) is None:
        return bound
    for variant in list(sizes.variants):
        if assumed_sizes(variant).violated(args) is None:
            return variant
    return None


def _record_device_checks() -> None:
    """Device code calls go through ``_CheckForIndexCalls.retry_call``: keep the
    condition of each ``torch._check`` (and the others of its family) there in the
    compile environment, as its guard is filed under Helion's frames, not the
    kernel's (``_is_branch``). The routing was checked against Helion 1.4.0 (the
    pin); ``test_device_check_is_an_assumed_size`` fails if it changes and such
    checks are silently dropped again."""
    from helion._compiler.compile_environment import CompileEnvironment
    from helion.language.tile_proxy import _CheckForIndexCalls

    original = _CheckForIndexCalls.retry_call.__func__
    if getattr(original, "_helion_mlir_checks", False):
        return
    # Where each takes its condition: (position, keyword).
    takes = {
        torch._check: (0, "cond"),
        torch._check_index: (0, "cond"),
        torch._check_value: (0, "cond"),
        torch._check_type: (0, "cond"),
        torch._check_not_implemented: (0, "cond"),
        torch._check_with: (1, "cond"),
    }

    def retry_call(
        cls: type, fn: object, proxy_args: Sequence[object], proxy_kwargs: dict
    ) -> object:
        try:
            where = takes.get(fn)  # type: ignore[call-overload]
        except TypeError:  # unhashable
            where = None
        if where is not None and CompileEnvironment.has_current():
            position, keyword = where
            cond = (
                proxy_args[position]
                if len(proxy_args) > position
                else proxy_kwargs.get(keyword)
            )
            if isinstance(cond, torch.SymBool):
                env = CompileEnvironment.current()
                env.__dict__.setdefault("_helion_mlir_checks", []).append(
                    cond.node.expr
                )
        return original(cls, fn, proxy_args, proxy_kwargs)

    retry_call._helion_mlir_checks = True  # type: ignore[attr-defined]
    _CheckForIndexCalls.retry_call = classmethod(retry_call)  # type: ignore[assignment]


def install(Kernel: type, BoundKernel: type, MLIRBackend: type) -> None:
    _record_device_checks()
    original = Kernel.bind
    if getattr(original, "_helion_mlir_size_variants", False):
        return
    backend_name = MLIRBackend().name

    def bind(self: Kernel, args: tuple[object, ...]) -> BoundKernel:
        bound = original(self, args)
        if self.settings.backend != backend_name:
            return bound
        if (found := find_variant(bound, args)) is not None:
            return found
        variant = BoundKernel(self, self.normalize_args(*args))
        if (reason := assumed_sizes(variant).violated(args)) is not None:
            raise UnsupportedOperationError(
                f"{self.name}: an op that needs a size known only at run time",
                reason=f"the trace assumes that {reason}",
                alternatives=[
                    "static_shapes=True",
                    "torch.gather instead of torch.take_along_dim",
                ],
            )
        assumed_sizes(bound).variants.append(variant)
        return variant

    original_call = BoundKernel.__call__

    def call(self: BoundKernel, *args: object) -> object:
        """A bound kernel called directly can't turn to a variant."""
        if (
            self.kernel.settings.backend == backend_name
            and not _takes_any_size(self)
            and (reason := assumed_sizes(self).violated(args)) is not None
        ):
            raise ValueError(
                f"{self.kernel.name}: this bound kernel is only right if {reason}; call "
                "the kernel itself, which compiles one for these sizes"
            )
        return original_call(self, *args)

    bind._helion_mlir_size_variants = True  # type: ignore[attr-defined]
    Kernel.bind = bind
    BoundKernel.__call__ = call
