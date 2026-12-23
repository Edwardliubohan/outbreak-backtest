"""EPSEIRV from Liu (2023), with the knobs needed to stress test it.

Force of infection per day is mu * (1 - exp(-a * I)). Two things follow from the algebra.

* When a * I is small it equals mu * a * I. That is a standard SEIRV with beta = mu * a * N, so
  mu, p, r and population density only ever enter as one product.
* It can never exceed mu, so mu acts as a ceiling on daily risk. That is the one place where the
  model really differs from plain SEIRV.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize


@dataclass(frozen=True)
class EPSEIRVParams:
    population: float = 329_500_000
    immune: float = 40_623_844
    seed: float = 1.0  # people exposed on day 0
    mu: float = 2.96 / (np.pi * 4.56**2)  # the value the published notebook uses
    latent: float = 3.0
    infectious: float = 11.0
    vaccinated_per_day: float = 0.0018
    efficacy: float = 0.8
    vaccine_delay: float = 14.0


def simulate(beta: float, days: int, p: EPSEIRVParams) -> np.ndarray:
    """Daily (S, E, I, R, V) from day 0. `beta` is mu * a * N, the early transmission rate."""
    a = beta / (p.mu * p.population)
    sigma, gamma, iota = 1 / p.latent, 1 / p.infectious, 1 / p.vaccine_delay
    psi = p.vaccinated_per_day * p.efficacy

    def rhs(_, x):
        s, e, i, _, v = x
        foi = p.mu * -np.expm1(-a * i)
        return [
            -foi * s - psi * s,
            foi * (s + v) - sigma * e,
            sigma * e - gamma * i,
            gamma * i + iota * v,
            psi * s - foi * v - iota * v,
        ]

    x0 = [p.population - p.seed - p.immune, p.seed, 0.0, p.immune, 0.0]
    sol = solve_ivp(rhs, (0, days - 1), x0, t_eval=np.arange(days), rtol=1e-7, atol=1e-3)
    return sol.y.T


def prevalence(beta: float, days: int, p: EPSEIRVParams) -> np.ndarray:
    x = simulate(beta, days, p)
    return (x[:, 1] + x[:, 2]) / p.population


def fit(observed: np.ndarray, p: EPSEIRVParams) -> tuple[float, float]:
    """Best beta by root mean square error against observed prevalence, and that error."""
    y = np.asarray(observed)

    def loss(log_beta: float) -> float:
        return float(np.sqrt(np.mean((prevalence(np.exp(log_beta), len(y), p) - y) ** 2)))

    grid = np.linspace(np.log(0.05), np.log(8.0), 60)
    values = [loss(b) for b in grid]
    best = grid[int(np.argmin(values))]
    r = minimize(lambda b: loss(b[0]), [best], method="Nelder-Mead", options={"xatol": 1e-4})
    return float(np.exp(r.x[0])), float(r.fun)


def initial_reproduction_number(beta: float, p: EPSEIRVParams, susceptible: bool = True) -> float:
    """Secondary cases per early case. `susceptible=True` discounts people already immune."""
    s = (p.population - p.immune) / p.population if susceptible else 1.0
    return beta * p.infectious * s
