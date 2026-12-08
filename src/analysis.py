"""Paired moving-block intervals for pre-aggregated, matched replay days."""
import numpy as np


def paired_interval(first, second, block_days=7, resamples=2000, seed=6885):
    """Input shape (seeds, calendar days, 3) in USD, delivered and target kWh."""
    first, second = np.asarray(first,dtype=np.float64), np.asarray(second,dtype=np.float64)
    if first.ndim != 3 or first.shape != second.shape or first.shape[2] != 3 or first.shape[0] == 0:
        raise ValueError('Expected matched seed, day, metric arrays')
    days = first.shape[1]
    if not 1 <= block_days <= days or resamples <= 0:
        raise ValueError('Invalid moving-block design')
    if (not np.isfinite(first).all() or not np.isfinite(second).all()
        or (first < 0).any() or (second < 0).any()
        or not np.array_equal(first[:,:,2],second[:,:,2])):
        raise ValueError('Invalid or mismatched replay totals')
    each = (days + block_days - 1)//block_days
    rng = np.random.default_rng(seed)
    delta = []
    undefined = 0
    for starts in rng.integers(0,days-block_days+1,size=(resamples,each)):
        indexes = (starts[:,None]+np.arange(block_days)).ravel()[:days]
        a,b = first[:,indexes,:].sum(axis=1),second[:,indexes,:].sum(axis=1)
        valid = (a[:,2] > 0) & (b[:,2] > 0)
        fulfillment = np.mean(a[:,1]/a[:,2]-b[:,1]/b[:,2]) if valid.all() else np.nan
        delta.append((np.mean(a[:,0]-b[:,0]),fulfillment))
        undefined += not valid.all()
    cost, fulfillment = np.array(delta).T
    return {'cost_usd':np.percentile(cost,[2.5,97.5]).tolist(),
            'fulfillment':np.nanpercentile(fulfillment,[2.5,97.5]).tolist()
            if undefined < resamples else None,
            'undefined_fulfillment_resamples':undefined,'block_days':block_days,
            'resamples':resamples,'seed':seed}
