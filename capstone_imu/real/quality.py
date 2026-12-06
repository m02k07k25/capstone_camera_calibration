"""Conservative coverage masks: interpolate short holes, keep long holes out of windows."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import median_filter


def contiguous_ranges(mask: np.ndarray) -> list[tuple[int, int]]:
    edges=np.flatnonzero(np.diff(np.r_[False,np.asarray(mask,bool),False].astype(np.int8)))
    return [(int(a),int(b)) for a,b in zip(edges[::2],edges[1::2])]


def interpolation_coverage(source_time, target_time, max_gap_s=.06):
    """A target is usable only at a sample or between close bracketing samples.

    No endpoint extrapolation is considered observed. A long gap stays invalid even
    if numerical interpolation produces finite placeholder values inside it.
    """
    t=np.asarray(source_time,dtype=float);q=np.asarray(target_time,dtype=float)
    if len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Source timestamps must be finite, unique and increasing')
    if max_gap_s<=0:raise ValueError('max_gap_s must be positive')
    index=np.clip(np.searchsorted(t,q),1,len(t)-1)
    exact=(np.abs(q-t[index])<1e-8)|(np.abs(q-t[index-1])<1e-8)
    return (q>=t[0])&(q<=t[-1])&((t[index]-t[index-1]<=max_gap_s)|exact)


def filter_valid_runs(values, valid, fs=50., cutoff=6.):
    """Filter each valid run separately so a filled long hole cannot contaminate it."""
    result=np.asarray(values,dtype=float).copy()
    sos=butter(4,cutoff,btype='lowpass',fs=fs,output='sos')
    for a,b in contiguous_ranges(valid):
        if b-a>15:result[a:b]=sosfiltfilt(sos,result[a:b],axis=0)
    return result


def valid_window_starts(valid, window=250, stride=125):
    """50% overlap inside each valid run; never join the two sides of a hole."""
    if window<1 or stride<1:raise ValueError('Window and stride must be positive')
    starts=[]
    for a,b in contiguous_ranges(valid):
        if b-a>=window:
            starts.extend(range(a,b-window+1,stride))
    return np.asarray(starts,dtype=np.int64)


class InitialStaticError(ValueError):
    """No usable initial neutral-pose interval was observed."""


def _quiet_mask(streams, q, threshold_rad_s):
    covered = np.ones(len(q), bool)
    motion = np.zeros(len(q))
    for t, gyro in streams:
        covered &= interpolation_coverage(t, q, .10)
        motion = np.maximum(motion, np.interp(q, t, np.linalg.norm(gyro, axis=1)))
    return covered & (median_filter(motion, size=5, mode='nearest') < threshold_rad_s)


def find_initial_static(streams,threshold_rad_s=.10):
    """Find the actual quiet N-pose interval at recording onset, using IMUs only.

    `streams` is a sequence of (timestamps, raw physical gyro) pairs. Warmup samples
    can extend a still interval before zero. Never choose a later motion plateau
    (e.g. a held raised arm) as if it were the known initial N-pose.
    """
    q=np.arange(-2.,2.51,.02)
    quiet = _quiet_mask(streams, q, threshold_rad_s)
    candidates=[]
    for a,b in contiguous_ranges(quiet):
        begin,end=q[a]+.06,q[b-1]-.06
        if end-begin<.3:continue
        if begin<=0<=end:candidates.append((0.,begin,end))
        elif -.5<=end<0:candidates.append((-end,begin,end))
        elif 0<begin<=.6:
            # A brief initial hand adjustment may precede the still N-pose.
            # Reject a later raised-arm hold by bounding all preceding rotation.
            prior=q[(q>=0)&(q<begin)]
            excursion=0.
            for t,gyro in streams:
                speed=np.interp(prior,t,np.linalg.norm(gyro,axis=1))
                excursion=max(excursion,float(speed.sum()*.02))
            if excursion<=np.radians(10):candidates.append((begin+.1,begin,end))
    if not candidates:raise InitialStaticError('No sufficiently long quiet interval at or immediately before the known initial N-pose')
    _,begin,end=min(candidates)
    return (float(max(begin,-1.5)),float(min(end,1.5)))


def find_preamble_static(streams, preamble_s):
    """Look for a stationary pose compatible with calibration inside a guided countdown."""
    q = np.arange(0., preamble_s, .02)
    quiet = _quiet_mask([(t, gyro) for t, gyro, _, _ in streams], q, .10)
    # A motion pause is useful only if gravity agrees with each sensor's neutral pose.
    min_cosine = np.cos(np.radians(35))
    candidates = []
    for a, b in contiguous_ranges(quiet):
        begin, end = float(q[a] + .06), float(q[b-1] - .06)
        if end - begin < .4:
            continue
        for t, _, accel, reference in streams:
            samples = accel[(t >= begin) & (t <= end)]
            if len(samples) < 15:
                break
            up = samples.mean(axis=0)
            norm_product = np.linalg.norm(up) * np.linalg.norm(reference)
            if not (norm_product > 0 and np.dot(up, reference) / norm_product >= min_cosine):
                break
        else:
            candidates.append((begin, end))
    return max(candidates, key=lambda band: band[1] - band[0], default=None)


def relative_rotation_valid(first,second,max_deg=120.):
    """Conservative gross-inconsistency mask for the pelvis/chest in this protocol."""
    relative=np.swapaxes(first,-1,-2)@second
    cosine=(np.trace(relative,axis1=-2,axis2=-1)-1)/2
    angle=np.degrees(np.arccos(np.clip(cosine,-1,1)))
    return np.isfinite(angle)&(angle<=max_deg),angle


def latch_invalid_after_failure(valid,guard_frames=0):
    """A gross mount/reference failure stays invalid until a new calibration."""
    if guard_frames<0:raise ValueError('guard_frames must be non-negative')
    bad=np.zeros(len(valid),bool);indices=np.flatnonzero(~np.asarray(valid,bool))
    if len(indices):bad[max(0,int(indices[0])-guard_frames):]=True
    return bad
