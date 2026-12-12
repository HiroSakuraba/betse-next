"""JAX-differentiable Hodgkin-Huxley voltage-gated ion channels matching BETSE.

Implements:
- Nav1.2 (Hammil et al. 1991, betse/science/channels/vg_na.py:131)
- Kv1.2  (Sprunger et al. 1996, betse/science/channels/vg_k.py:180)
- Kir2.1 (Makary et al. 2005, betse/science/channels/vg_k.py:730)

All gating updates use BETSE's semi-implicit Euler formula (channelsabc.py:57-58)
with smooth singularity-free rate functions so JAX autodiff remains finite everywhere.
"""

from __future__ import annotations

from typing import NamedTuple
import jax.numpy as jnp

from betse_next.config import ChannelConfig


class ChannelState(NamedTuple):
    """Gating variables for Nav1.2, Kv1.2, and Kir2.1 across all N cells."""

    nav_m: jnp.ndarray  # (N,)
    nav_h: jnp.ndarray  # (N,)
    kv_m: jnp.ndarray   # (N,)
    kv_h: jnp.ndarray   # (N,)
    kir_m: jnp.ndarray  # (N,)
    kir_h: jnp.ndarray  # (N,)


def _vtrap(x: jnp.ndarray, scale: float) -> jnp.ndarray:
    """Smooth, differentiable x / (1 - exp(-x / scale)) matching Taylor limit at x=0."""
    u = x / scale
    small = jnp.abs(u) < 1.0e-5
    u_safe = jnp.where(small, 1.0, u)
    general = x / (-jnp.expm1(-u_safe))
    taylor = scale * (1.0 + 0.5 * u + (u * u) / 12.0)
    return jnp.where(small, taylor, general)


def _nav1p2_rates(v_mV: jnp.ndarray):
    """Exact BETSE Nav1.2 (Hammil 1991) m_inf, m_tau, h_inf, h_tau [ms]."""
    x_a = (v_mV - 10.0) + 35.0
    x_b = -(v_mV - 10.0) - 35.0
    m_alpha = 0.182 * _vtrap(x_a, 9.0)
    m_beta = 0.124 * _vtrap(x_b, 9.0)
    m_sum = jnp.maximum(m_alpha + m_beta, 1.0e-12)
    m_inf = m_alpha / m_sum
    m_tau = 1.0 / m_sum

    h_inf = 1.0 / (1.0 + jnp.exp(jnp.clip((v_mV + 55.0) / 6.2, -60.0, 60.0)))
    h_a = 0.024 * _vtrap((v_mV - 10.0) + 50.0, 5.0)
    h_b = 0.0091 * _vtrap(-(v_mV - 10.0) - 75.000123, 5.0)
    h_tau = 1.0 / jnp.maximum(h_a + h_b, 1.0e-12)
    return m_inf, m_tau, h_inf, h_tau


def _kv1p2_rates(v_mV: jnp.ndarray):
    """Exact BETSE Kv1.2 (Sprunger 1996) m_inf, m_tau, h_inf, h_tau [ms]."""
    m_inf = 1.0 / (1.0 + jnp.exp(jnp.clip(-(v_mV + 21.0) / 11.3943, -60.0, 60.0)))
    m_tau = 150.0 / (1.0 + jnp.exp(jnp.clip((v_mV + 67.56) / 34.1479, -60.0, 60.0)))
    h_inf = 1.0 / (1.0 + jnp.exp(jnp.clip((v_mV + 22.0) / 11.3943, -60.0, 60.0)))
    h_tau = 15000.0 / (1.0 + jnp.exp(jnp.clip(-(v_mV + 46.56) / 44.1479, -60.0, 60.0)))
    return m_inf, m_tau, h_inf, h_tau


def _kir2p1_rates(v_mV: jnp.ndarray):
    """Exact BETSE Kir2.1 (Makary 2005) m_inf, m_tau, h_inf, h_tau [ms]."""
    m_inf = 1.0 / (1.0 + jnp.exp(jnp.clip((v_mV + 96.48) / 23.26, -60.0, 60.0)))
    m_tau = 3.7 - 3.37 / (1.0 + jnp.exp(jnp.clip((v_mV + 32.9) / 27.93, -60.0, 60.0)))
    h_inf = 1.0 / (1.0 + jnp.exp(jnp.clip((v_mV + 168.28) / -44.13, -60.0, 60.0)))
    h_tau = 0.85 + 306.3 / (1.0 + jnp.exp(jnp.clip((v_mV + 118.29) / -27.23, -60.0, 60.0)))
    return m_inf, m_tau, h_inf, h_tau


def init_channel_state(vm: jnp.ndarray) -> ChannelState:
    """Initialize all HH gates at steady-state equilibrium for initial Vmem [V]."""
    v_mV = vm * 1.0e3
    nm, _, nh, _ = _nav1p2_rates(v_mV)
    km, _, kh, _ = _kv1p2_rates(v_mV)
    rm, _, rh, _ = _kir2p1_rates(v_mV)
    return ChannelState(nav_m=nm, nav_h=nh, kv_m=km, kv_h=kh, kir_m=rm, kir_h=rh)


def step_channels(
    ch: ChannelState,
    vm: jnp.ndarray,
    dt: float,
    cfg: ChannelConfig,
    nav_scale: jnp.ndarray | float = 1.0,
    kv_scale: jnp.ndarray | float = 1.0,
    kir_scale: jnp.ndarray | float = 1.0,
) -> tuple[ChannelState, jnp.ndarray, jnp.ndarray]:
    """Advance HH gates via semi-implicit Euler and return extra (Dm_Na, Dm_K) [m^2/s]."""
    v_mV = vm * 1.0e3
    dt_ms = dt * 1.0e3

    def _imp(x, x_inf, x_tau):
        return (x_tau * x + dt_ms * x_inf) / (x_tau + dt_ms)

    nm_inf, nm_tau, nh_inf, nh_tau = _nav1p2_rates(v_mV)
    km_inf, km_tau, kh_inf, kh_tau = _kv1p2_rates(v_mV)
    rm_inf, rm_tau, rh_inf, rh_tau = _kir2p1_rates(v_mV)

    ch_next = ChannelState(
        nav_m=_imp(ch.nav_m, nm_inf, nm_tau),
        nav_h=_imp(ch.nav_h, nh_inf, nh_tau),
        kv_m=_imp(ch.kv_m, km_inf, km_tau),
        kv_h=_imp(ch.kv_h, kh_inf, kh_tau),
        kir_m=_imp(ch.kir_m, rm_inf, rm_tau),
        kir_h=_imp(ch.kir_h, rh_inf, rh_tau),
    )

    p_nav = (ch_next.nav_m ** 3) * ch_next.nav_h
    p_kv = ch_next.kv_m * ch_next.kv_h
    p_kir = ch_next.kir_m * (ch_next.kir_h ** 2)

    dDm_Na = (cfg.nav1p2_max_Dm * nav_scale * p_nav) if cfg.enable_nav1p2 else jnp.zeros_like(vm)
    dDm_K = (
        (cfg.kv1p2_max_Dm * kv_scale * p_kv if cfg.enable_kv1p2 else 0.0)
        + (cfg.kir2p1_max_Dm * kir_scale * p_kir if cfg.enable_kir2p1 else 0.0)
    )
    if isinstance(dDm_K, float):
        dDm_K = jnp.zeros_like(vm)

    return ch_next, dDm_Na, dDm_K
