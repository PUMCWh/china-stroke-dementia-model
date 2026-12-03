"""Define the 30-day stroke fatality inputs and their draws."""
import numpy as np
from scipy.special import expit, logit

AGES_30DAY = (40,50,60,70,80,90)
FATALITY_POINT = (.130,.108,.086,.147,.313,.511)
LOW = (.040,.0669,.0604,.1149,.2629,.4078)
HIGH = (.219,.148,.111,.179,.362,.614)
FATALITY_SEED = 20261126
DRAW_FIELDS = tuple(f"fatality_30day_age{a}" for a in AGES_30DAY)


def draw_fatalities(n_draws):
    rng = np.random.Generator(np.random.PCG64(FATALITY_SEED))
    z = rng.standard_normal((n_draws,len(AGES_30DAY)))
    scale = (logit(HIGH)-logit(LOW))/3.92
    return expit(logit(FATALITY_POINT)+scale*z)
