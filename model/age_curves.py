"""Fit trial entry ages and age-specific dementia prevalence."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import root
from scipy.special import expit, logit, ndtr

from literature import CONSTANTS

AGE_TARGET = np.array([63.0, 9.3, 0.659])
CHAN_AGE = np.arange(57, 98, 5)
CHAN_P = np.array([.68, 1.35, 2.58, 4.76, 8.50, 14.63, 24.32, 39.03, 60.47]) / 100
TAIL_PROB = 1e-16


def age_mass(location, scale, shape):
    # The integration grid extends past the point where the remaining probability is negligible.
    minimum = 40
    right = max(minimum + 1, int(np.ceil(location + 9 * scale)))
    age = np.arange(minimum, right)
    nodes, weights = np.polynomial.legendre.leggauss(24)
    z = (age[:, None] + (nodes + 1) / 2 - location) / scale
    density = np.sqrt(2 / np.pi) / scale * np.exp(-z**2 / 2) * ndtr(shape * z)
    mass = density @ weights / 2
    tail_bound = 2 * ndtr((location - right) / scale) / mass.sum()
    assert tail_bound < TAIL_PROB
    return age, mass / mass.sum(), float(tail_bound)


def age_moments(age, mass):
    mean = mass @ age
    return np.array([mean, np.sqrt(mass @ (age - mean)**2), mass[age >= 60].sum()])


def fit_age():
    def residual(x):
        age, mass, _ = age_mass(x[0], np.exp(x[1]), x[2])
        return (age_moments(age, mass) - AGE_TARGET) / [9.3, 9.3, .1]

    result = root(residual, [74, np.log(15), -2.3], tol=1e-11)
    location, log_scale, shape = result.x
    age, mass, bound = age_mass(location, np.exp(log_scale), shape)
    actual = age_moments(age, mass)
    assert np.max(np.abs(actual - AGE_TARGET)) < 1e-8, (result.message, actual)
    return age, mass, {
        "location": location, "scale": np.exp(log_scale), "shape": shape,
        "mean": actual[0], "sd": actual[1], "fraction_ge60": actual[2],
        "mass_at_or_above_100": mass[age >= 100].sum(),
        "quadrature_upper_endpoint": int(age[-1] + 1), "conditional_tail_upper_bound": bound,
    }


def chan_log_odds(x):
    table = logit(CHAN_P)
    fit = PchipInterpolator(CHAN_AGE, table, extrapolate=False)
    low = table[0] + (x - CHAN_AGE[0]) * (table[1] - table[0]) / 5
    high = table[-1] + (x - CHAN_AGE[-1]) * (table[-1] - table[-2]) / 5
    return np.where(x < CHAN_AGE[0], low, np.where(x > CHAN_AGE[-1], high, fit(x)))


def prevalence_at(x, offsets):
    return expit(chan_log_odds(x) + np.interp(x, [65, 75, 85], offsets))


def scale_chan(pop2020):
    inputs = CONSTANTS.loc[["J21", "J22", "J23"]]
    assert inputs.unit.eq("%").all() and inputs.source_id.eq("Jia2020").all()
    target = inputs.value.to_numpy(dtype=float) / 100
    groups = (slice(60, 70), slice(70, 80), slice(80, 101))

    def weighted_means(offsets):
        curve = prevalence_at(np.arange(101) + .5, offsets)
        return np.array([np.average(curve[g], weights=pop2020[g]) for g in groups])

    fit = root(lambda offsets: weighted_means(offsets) - target, np.zeros(3), tol=1e-11)
    got = weighted_means(fit.x)
    assert np.max(np.abs(got - target)) < 1e-10, fit.message
    return fit.x, {"csv_target": target.tolist(), "weighted_result": got.tolist(),
                   "logit_offsets_65_75_85": fit.x.tolist()}
