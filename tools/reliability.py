"""Fit a small score on fixed training features and calibrate on separate photos."""
import itertools
import math


def fit(rows, columns=tuple(range(15))):
    if not rows or any(r['split']!='fit' for r in rows):
        raise ValueError('score fitting rows only')
    valid = [r for r in rows if r['pred']]
    if not valid:
        raise ValueError('no nonempty candidates')
    import numpy as np
    x = np.array([r['e'] for r in valid])[:, columns]
    y = np.array([r['text']==r['pred'] for r in valid],float)
    w = np.zeros(len(columns))
    reg = np.eye(len(w))*2
    for _ in range(25):
        p = 1/(1+np.exp(-x@w))
        update = np.linalg.solve((x.T*(p*(1-p)))@x+reg, x.T@(p-y)+reg@w)
        w -= update
        if max(abs(update))<1e-9:
            break
    result = np.zeros(len(valid[0]['e']))
    result[list(columns)] = w
    return result.tolist()


def combine(first, second, ranking):
    """Rank two readings from the same network, then measure agreement separately."""
    def rank(row):
        if not row['pred']:
            return -40.
        if len(row['e']) != len(ranking):
            raise ValueError('unexpected evidence length')
        return sum(a*b for a,b in zip(row['e'], ranking))
    if (first['path'],first['split'],first.get('text')) != (second['path'],second['split'],second.get('text')):
        raise ValueError('unpaired views')
    x,y = rank(first),rank(second)
    if x<y:
        first,second = second,first
        y = x
    agree = float(first['pred']==second['pred'])
    weaker = max(-8.,min(8.,y))
    return dict(first,e=first['e']+[agree,weaker,agree*weaker])


def calibrate(rows, precision, max_wrong):
    """Maximize correct outputs under both conditional and per-input risk limits."""
    if not rows or any(r['split']!='cal' for r in rows):
        raise ValueError('calibration rows only')
    ranked = sorted((r for r in rows if r['pred']),key=lambda r:-r['score'])
    n = correct = 0
    best = None
    for score, group in itertools.groupby(ranked,key=lambda r:r['score']):
        if not math.isfinite(score) or not 0<score<=1:
            raise ValueError('invalid score')
        for r in group:
            n += 1
            correct += r['pred']==r['text']
        if n>=100 and correct>=precision*n and n-correct<=max_wrong:
            best = max(best or (0,0), (correct,score))
    if not best:
        raise ValueError('risk targets infeasible')
    return best[1]
