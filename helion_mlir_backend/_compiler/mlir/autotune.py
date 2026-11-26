"""Autotuning: Helion's local autotune cache, keyed by the kernel's target, and
a search of the whole space when it is small.

Helion's :class:`LocalAutotuneCache` derives its key from a GPU (or TPU/MPS)
device and has no CPU entry, so the MLIR backend uses this subclass instead: the
kernel's target names the hardware and its default pipeline the runtime.

Helion's default search (``LFBOTreeSearch``) benchmarks a tenth of the current
best config and its new neighbours, and stops once that is a single config. In a
space of a few block sizes a config has fewer than 19 neighbours, so the search
ends after the default config; :func:`whole_space` lists such a space so that
every config of it is tried.
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import math
import textwrap
from typing import TYPE_CHECKING

from helion.autotuner.base_cache import LooseAutotuneCacheKey
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.autotuner.local_cache import LocalAutotuneCache

from ..targets import resolve_target

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from helion.autotuner.base_search import BaseAutotuner
    from helion.autotuner.config_spec import ConfigSpec
    from helion.runtime.config import Config
    from helion.runtime.kernel import BoundKernel

AUTOTUNE_CACHE = "MLIRAutotuneCache"
"""Name under which the cache is registered in ``helion.autotuner.cache_classes``."""
CPU_AUTOTUNE_CACHE = "MLIRCpuAutotuneCache"
"""The name the cache had when it served only the CPU (still registered)."""


class MLIRAutotuneCache(LocalAutotuneCache):
    """Best configs on disk, keyed by the target's hardware and default pipeline."""

    def _generate_key(self) -> LooseAutotuneCacheKey:
        bound = self.kernel
        in_memory = bound.kernel._create_bound_kernel_cache_key(
            bound, tuple(self.args), bound.kernel._base_specialization_key(self.args)
        )
        source = textwrap.dedent(inspect.getsource(bound.kernel.fn))
        target = resolve_target(bound.env.device)
        pipeline = target.default_pipeline()
        return LooseAutotuneCacheKey(
            specialization_key=in_memory.specialization_key,
            extra_results=in_memory.extra_results,
            kernel_source_hash=hashlib.sha256(source.encode("utf-8")).hexdigest(),
            hardware=target.hardware_name(),
            runtime_name=f"lighthouse-{target.name}-{pipeline}",
            backend=bound.env.backend.name,
            config_spec_hash=bound.config_spec.structural_fingerprint_hash(
                advanced_controls_files=self.autotuner.settings.autotune_search_acf
                or None
            ),
            extra_cache_key=bound.extra_cache_key(),
            best_of_k=self.autotuner.settings.autotune_best_of_k,
        )


def whole_space(config_spec: ConfigSpec, limit: int) -> list[Config] | None:
    """Every config of ``config_spec``'s search space, if the space has at least
    two and at most ``limit`` and only power-of-two, enum and boolean fields;
    else ``None``."""
    generation = config_spec.create_config_generation()
    choices: list[list[object]] = []
    for fragment in generation.flat_spec:
        if isinstance(fragment, PowerOfTwoFragment):
            low, high = fragment.low.bit_length(), fragment.high.bit_length()
            choices.append([1 << bit for bit in range(low - 1, high)])
        elif isinstance(fragment, EnumFragment):
            searched = fragment.search_choices
            choices.append(list(fragment.choices if searched is None else searched))
        elif isinstance(fragment, BooleanFragment):
            choices.append([False, True])
        else:
            return None
    if not 2 <= math.prod(map(len, choices)) <= limit:
        return None
    return [generation.unflatten(list(flat)) for flat in itertools.product(*choices)]


def whole_space_autotuner(
    configs: list[Config],
) -> Callable[..., BaseAutotuner]:
    """An ``autotuner_fn`` that benchmarks ``configs`` (Helion's
    :class:`FiniteSearch`) behind the kernel's autotune cache, as Helion's
    default ``autotuner_fn`` wraps its search."""

    def autotuner_fn(
        bound_kernel: BoundKernel, args: Sequence[object], **kwargs: object
    ) -> BaseAutotuner:
        from helion.autotuner import FiniteSearch
        from helion.autotuner import cache_classes

        def factory() -> FiniteSearch:
            return FiniteSearch(bound_kernel, args, configs)

        cache_cls = cache_classes[bound_kernel.settings.autotune_cache]
        return cache_cls(factory(), autotuner_factory=factory)

    return autotuner_fn
