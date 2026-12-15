"""Pretrained background CMD flow as a coordinate distribution on raw data.

``pretrain_bkg_cmd_flow.py`` trains a ``thalweg.distributions.FlowDensity`` on
*standardized* (zero mean, unit variance) colour/magnitude/phi1 values, for
numerical stability. `CalibratedFlowDensity` composes that flow with the saved
standardization statistics, so it can be built and evaluated directly on raw
magnitudes and raw phi1, like every other coordinate distribution in a
``thalweg.ModelComponent``. It also applies the log-Jacobian of the
standardization, so the log-density is in physical units (mag^-2), as if the
flow had been fit to raw data. This matters because the mixture likelihood adds
this term (in log space) to the other, physical-unit coordinate terms (pm1, pm2,
rv, ...) when it compares components.

`FrozenLogProb` replaces the flow during SVI by its precomputed per-star
log-densities, which are constant over the fit.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from jax.typing import ArrayLike
from thalweg.distributions import FlowDensity


class CalibratedFlowDensity(dist.Distribution):
    """A ``FlowDensity`` with affine standardization of its event and conditioning variables.

    The flow was trained on standardized inputs; this wrapper standardizes raw
    inputs on the way in, un-standardizes samples on the way out and subtracts
    the log-Jacobian, so it can be used directly on raw-unit data. It follows the
    conditioning convention of the thalweg distributions (e.g. ``NormalSpline``,
    ``FlowDensity``): ``x`` is fixed at construction but can be overridden by
    passing ``x`` to `log_prob` or `sample`.

    Parameters
    ----------
    flow : flowjax.distributions.AbstractDistribution
        Conditional flow trained on standardized inputs (see
        ``pretrain_bkg_cmd_flow.py``).
    norm_stats : dict of str to dict
        Standardization statistics as saved by ``pretrain_bkg_cmd_flow.save_flow``
        (in ``<prefix>_meta.json``): ``{column: {"mean": float, "std": float}}``
        for every event column and for the conditioning column.
    x : array_like, optional
        Raw (unstandardized) conditioning values, e.g. phi1 in degrees.
    event_columns : tuple of str, optional
        Keys of ``norm_stats`` for the modeled event dimensions, in the order of
        the flow's event axis. Default ``("g_0", "r_0")``.
    cond_column : str, optional
        Key of ``norm_stats`` for the conditioning variable. Default ``"phi1"``.
    validate_args : bool, optional
        Passed to `numpyro.distributions.Distribution`.
    """

    def __init__(
        self,
        flow,
        norm_stats: dict[str, dict[str, float]],
        x: ArrayLike | None = None,
        *,
        event_columns: tuple[str, ...] = ("g_0", "r_0"),
        cond_column: str = "phi1",
        validate_args: bool | None = None,
    ) -> None:
        self.norm_stats = norm_stats
        self.event_columns = event_columns
        self.cond_column = cond_column

        self._loc = jnp.array([norm_stats[c]["mean"] for c in event_columns])
        self._scale = jnp.array([norm_stats[c]["std"] for c in event_columns])
        # log|d(raw)/d(standardized)|, constant since the map is affine.
        self._log_jac = jnp.sum(jnp.log(self._scale))

        x_std = None if x is None else self._standardize_cond(jnp.asarray(x))
        self._flow_density = FlowDensity(flow, x=x_std, validate_args=validate_args)

        super().__init__(
            batch_shape=self._flow_density.batch_shape,
            event_shape=self._flow_density.event_shape,
            validate_args=validate_args,
        )

    def _standardize_cond(self, x: jax.Array) -> jax.Array:
        s = self.norm_stats[self.cond_column]
        return (x - s["mean"]) / s["std"]

    def sample(
        self,
        key: jax.Array,
        sample_shape: Any = (),
        x: ArrayLike | None = None,
    ) -> jax.Array | Any:
        """Draw raw-unit (magnitude, magnitude) samples from the flow.

        Parameters
        ----------
        key : jax.Array
            PRNG key.
        sample_shape : tuple, optional
            Shape of the sample batch.
        x : array_like, optional
            Raw conditioning values; defaults to the ``x`` given at construction.

        Returns
        -------
        jax.Array
            Samples in raw units, last axis ordered as ``event_columns``.
        """
        x_std = None if x is None else self._standardize_cond(jnp.asarray(x))
        std_sample = self._flow_density.sample(key, sample_shape=sample_shape, x=x_std)
        return std_sample * self._scale + self._loc

    def log_prob(self, value: ArrayLike, x: ArrayLike | None = None) -> jax.Array | Any:
        """Log density of raw-unit (magnitude, magnitude) values.

        Parameters
        ----------
        value : array_like
            Raw event values, last axis ordered as ``event_columns``.
        x : array_like, optional
            Raw conditioning values; defaults to the ``x`` given at construction.

        Returns
        -------
        jax.Array
            Log density in raw units (the standardization log-Jacobian is
            subtracted).
        """
        value = jnp.asarray(value)
        std_value = (value - self._loc) / self._scale
        x_std = None if x is None else self._standardize_cond(jnp.asarray(x))
        return self._flow_density.log_prob(std_value, x=x_std) - self._log_jac

    @property
    def support(self):
        """Support of the wrapped flow."""
        return self._flow_density.support


class FrozenLogProb(dist.Distribution):
    """Distribution that returns fixed, precomputed log-probabilities.

    Used in place of an expensive density whose value per star never changes
    during a fit. This is exact, not an approximation, when neither the density's
    parameters nor the values it is evaluated at change between calls. That holds
    for the background CMD term: the flow weights are frozen, ``x`` is the fixed
    per-star phi1 (not a sampled value; ``make_bkg_model_component`` attaches no
    learnable offsets to the background CMD term, unlike the stream's
    ``IsochroneCMD``), and the observed (g0, r0) are the same data at every step
    and particle. Evaluating the flow once, before SVI, removes its cost from the
    fit without changing the ELBO.

    ``sample`` is not implemented: there is no generative model behind the
    stored values. Code that needs samples from the background CMD flow (e.g.
    diagnostic CMD plots) should build a `CalibratedFlowDensity`.

    Parameters
    ----------
    log_probs : array_like
        Precomputed log-probabilities, one per observation, e.g.
        ``CalibratedFlowDensity(...).log_prob(value)``.
    event_shape : tuple of int, optional
        Event shape of the distribution being replaced, e.g. ``(2,)`` for a
        joint (mag1, mag2) CMD term. Only used for bookkeeping:
        ``ConcatenatedDistributions`` reads it to know how many data columns
        belong to this term. Default ``(2,)``.
    validate_args : bool, optional
        Passed to `numpyro.distributions.Distribution`.
    """

    def __init__(
        self,
        log_probs: ArrayLike,
        event_shape: tuple[int, ...] = (2,),
        validate_args: bool | None = None,
    ) -> None:
        self._log_probs = jnp.asarray(log_probs)
        super().__init__(
            batch_shape=self._log_probs.shape,
            event_shape=event_shape,
            validate_args=validate_args,
        )

    def log_prob(self, value: ArrayLike, x: ArrayLike | None = None) -> jax.Array | Any:
        """Return the precomputed log-probabilities.

        Parameters
        ----------
        value : array_like
            Ignored.
        x : array_like, optional
            Ignored.

        Returns
        -------
        jax.Array
            The ``log_probs`` given at construction.
        """
        return self._log_probs

    @property
    def support(self):
        """Real vectors (the stored values are not checked against data)."""
        return dist.constraints.real_vector
