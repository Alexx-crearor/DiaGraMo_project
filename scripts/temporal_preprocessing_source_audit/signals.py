"""Preprocessing interventions defined independently of labels and held-out results."""
import numpy as np

from diagramo.temporal.preprocessing import CONTINUOUS, RAW_CHANNELS, preprocess

CADENCE = 0.005  # source seconds convention, provenance report section 9
MIN_DT = 1e-4
MAX_DT = 8 * CADENCE
PATCH = 128
RAW_VARIANTS = ('T1', 'T2', 'T3', 'T4_clock', 'T4_scale')


def bounds(boundary):
    start = np.flatnonzero(boundary)
    return zip(start, np.r_[start[1:], len(boundary)])


def resample(raw, boundary):
    """Grid each valid contact segment from its own first clock value."""
    pieces = {key: [] for key in RAW_CHANNELS}
    for a, b in bounds(boundary):
        t = raw['time'][a:b]
        if b - a <= 1 or raw['pen_status'][a] == 0:
            for key in pieces:
                pieces[key].append(raw[key][a:b])
            continue
        duration = t[-1] - t[0]
        tolerance = 8 * np.spacing(max(1., np.max(np.abs(t))))
        grid = t[0] + CADENCE * np.arange(int(np.floor((duration + tolerance) / CADENCE)) + 1)
        if len(grid) > 1 and abs(t[-1] - grid[-1]) <= tolerance:
            grid[-1] = t[-1]
        else:
            if len(grid) > 1 and t[-1] - grid[-1] < MIN_DT:
                grid = grid[:-1]
            grid = np.r_[grid, t[-1]]
        if len(grid) == len(t) and np.max(np.abs(grid - t)) <= tolerance:
            grid = t.copy()  # preserve original float64 timestamps when already on grid
        at = np.searchsorted(t, grid).clip(1, len(t) - 1)
        closest = np.where(grid - t[at - 1] <= t[at] - grid, at - 1, at)
        for key, output in pieces.items():
            if key == 'time':
                values = grid
            elif key in ('x', 'y', 'pressure'):
                values = np.interp(grid, t, raw[key][a:b])
            else:
                values = raw[key][a:b][closest]
            output.append(values)
    return {key: np.concatenate(values) for key, values in pieces.items()}


def smooth(raw, boundary):
    """One fixed three-point smoother on contact, respecting irregular clocks."""
    result = dict(raw)
    interior = np.flatnonzero((~boundary[1:-1]) & (~boundary[2:]) & (raw['pen_status'][1:-1] == 1)) + 1
    t = raw['time']
    fraction = (t[interior] - t[interior - 1]) / (t[interior + 1] - t[interior - 1])
    for key in ('x', 'y', 'pressure'):
        v = raw[key]
        result[key] = v.copy()
        linear = v[interior - 1] + fraction * (v[interior + 1] - v[interior - 1])
        result[key][interior] = .5 * (v[interior] + linear)
    return result


def transform(record, name):
    raw = {key: np.asarray(record[key], dtype=np.float64) for key in RAW_CHANNELS}
    pen = raw['pen_status']
    if name == 'T4_clock':
        # Reuse ordinal-motion channels from preprocess with synthetic sample time.
        # Both the patch inventory and attention relationship see the pen-only cuts.
        ordinal = dict(raw, time=np.arange(len(pen), dtype=np.float64))
        pre = preprocess(ordinal)
        pre['values'] = pre['index_values']
        pre['physical'][:, 5:7] = 0
        return ordinal, pre
    if name == 'T4_scale':
        x, y = raw['x'] - raw['x'][0], raw['y'] - raw['y'][0]
        radius = max(float(np.sqrt(np.mean(x*x + y*y))), 1e-12)
        scaled = dict(raw, x=x / radius, y=y / radius, pressure=np.zeros_like(x))
        return scaled, preprocess(scaled)
    if name == 'T0':
        return raw, preprocess(raw)
    if name not in ('T1', 'T2', 'T3'):
        raise ValueError(name)
    d = np.diff(raw['time'])
    tolerance = 8 * np.spacing(max(1., np.max(np.abs(raw['time']))))
    maximum_dt = MAX_DT + tolerance
    boundary = np.r_[True, (np.diff(pen) != 0) | (d < MIN_DT) | (d > maximum_dt)]
    if name == 'T2':
        raw = resample(raw, boundary)
    if name == 'T3':
        raw = smooth(raw, boundary)
    pre = preprocess(raw, minimum_dt=MIN_DT, maximum_dt=maximum_dt)
    # Each backward velocity belongs to an interval midpoint. Acceleration uses
    # the separation of adjacent midpoints instead of just the latest interval.
    denominator = np.r_[0., (pre['dt'][1:] + pre['dt'][:-1]) / 2.]
    for a, v in [(11, 8), (12, 9)]:
        correct = np.zeros(len(denominator))
        np.divide(np.r_[0., np.diff(pre['physical'][:, v])], denominator, out=correct,
                  where=pre['acceleration_valid'])
        pre['physical'][:, a] = correct
        pre['values'][:, a] = np.sign(correct) * np.log1p(np.abs(correct))
    return raw, pre


def motion_summary(raw, pre):
    physical = pre['physical']
    t = raw['time']
    velocity = pre['velocity_valid']
    acceleration = pre['acceleration_valid']
    jerk_valid = acceleration[1:] & acceleration[:-1]
    # Acceleration estimates are associated with the midpoint of two velocity
    # midpoints, so jerk is divided by the separation of those locations.
    mid = t[:-1] + np.diff(t) / 2
    acceleration_time = np.r_[t[:2], mid[:-1] + np.diff(mid) / 2]
    jerk_signal = np.hypot(*np.diff(physical[:, 11:13], axis=0).T)[jerk_valid] / np.diff(acceleration_time)[jerk_valid]

    def rms(x):
        return float(np.sqrt(np.mean(np.square(x)))) if len(x) else None

    return dict(samples=len(t), segments=int(pre['boundary'].sum()), pen_transitions=int(np.count_nonzero(np.diff(raw['pen_status']))),
                duration=float(t[-1]-t[0]), duplicate=int(np.count_nonzero(pre['dt'][1:] == 0)),
                negative=int(np.count_nonzero(pre['dt'][1:] < 0)),
                tiny=int(physical[:, 18].sum()), large_gap=int(physical[:, 19].sum()),
                velocity_valid=int(velocity.sum()), acceleration_valid=int(acceleration.sum()),
                contact_path=float((physical[velocity, 10]*pre['dt'][velocity]).sum()),
                contact_time=float(pre['dt'][velocity].sum()), velocity_rms=rms(physical[velocity, 10]),
                acceleration_rms=rms(np.hypot(*physical[acceleration, 11:13].T)), jerk_rms=rms(jerk_signal))
