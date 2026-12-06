"""Use intact short fragments without inventing targets inside missing-data holes."""
from __future__ import annotations

import numpy as np
from .quality import contiguous_ranges


def fragment_windows(valid,window=250,stride=125,minimum_frames=50):
    """Return (start, observed length); any tail padding is outside real supervision.

    A five-second input may contain a one-to-five-second intact fragment followed
    by repeated boundary input. Padding never bridges a missing-data hole and
    must have zero target/evaluation mask. Evaluation stride=window visits each
    actual frame at most once.
    """
    if not 0<minimum_frames<=window or stride<1:raise ValueError('Invalid window settings')
    result=[]
    for a,b in contiguous_ranges(valid):
        for start in range(a,b,stride):
            length=min(window,b-start)
            if length>=minimum_frames:result.append((start,length))
    return result


def pad_fragment(features,targets,masks,window=250):
    length=len(features)
    if not 0<length<=window:raise ValueError('Fragment must contain 1..window observed frames')
    padding=window-length
    x=np.pad(features,((0,padding),(0,0)),mode='edge')
    y=np.pad(targets,((0,padding),(0,0),(0,0)),mode='constant')
    m=np.pad(masks,((0,padding),(0,0)),mode='constant')
    return x,y,m
