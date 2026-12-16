"""Store LiDAR height samples per map cell without filling unobserved cells."""

import numpy as np

CELL_M = .20
SIZE = 100


def elevation_columns(xyz, plane):
    x, y, z = xyz.T
    col = SIZE*.5-x/CELL_M
    row = SIZE*.5+y/CELL_M
    outside_vehicle = (abs(x) > 1.1) | (y < -2.7) | (y > 2.3)
    usable = (col >= 0) & (row >= 0) & (col < SIZE) & (row < SIZE) & outside_vehicle
    height = z.astype(np.float64) - (x*plane[0]+y*plane[1]+plane[2])
    usable &= np.isfinite(height) & (abs(height) < 100)
    cells = row[usable].astype(int)*SIZE+col[usable].astype(int)
    levels = np.rint(height[usable]*1000).astype(int)
    samples = np.unique(np.c_[cells,levels],axis=0)
    columns = []
    for group in np.split(samples,np.flatnonzero(np.diff(samples[:,0]))+1):
        if not len(group):
            continue
        h = group[:,1]
        columns.append([int(group[0,0]),bool(np.any(abs(h) <= 120)),h.tolist()])
    return dict(width=SIZE,height=SIZE,resolution_m=CELL_M,columns=columns)
