"""Domain registry: everything train.py needs to be domain-agnostic.

A domain bundles its environment constructor, tiered problem samplers, and
difficulty-tier names. Envs expose the rest of the per-domain surface as
methods (featurize, feature_dim, state_key), so solver/search/train never
import domain modules directly."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Domain:
    name: str
    make_env: Callable  # (**env_kwargs) -> env
    sample_by_level: Callable  # (n, rng, levels) -> {level: [problem]}
    levels: tuple[str, ...]  # in curriculum (easiest-first) order
    default_levels: tuple[str, ...]


def _prop() -> Domain:
    import prop_nd
    from prop_env import PropEnv

    def make_env(shaping=0.0, **kw):  # PropEnv has no shaping; drop it
        return PropEnv(**kw)

    return Domain("prop", make_env, prop_nd.sample_by_level,
                  tuple(prop_nd.DIFFICULTY), ("easy",))


def _pa() -> Domain:
    import pa
    from pa_env import PAEnv
    return Domain("pa", PAEnv, pa.sample_by_level,
                  tuple(pa.DIFFICULTY), ("trivial", "easy"))


DOMAINS: dict[str, Callable[[], Domain]] = {"prop": _prop, "pa": _pa}


def get_domain(name: str) -> Domain:
    return DOMAINS[name]()
