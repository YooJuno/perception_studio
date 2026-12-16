"""Evidence from a scene's nearby LiDAR returns for projected ground matches."""

import cv2
import numpy as np

IMAGE_BIN_PX = 6
FLOOR_RADIUS_M = .30
FLOOR_BAND_M = .12
FOREGROUND_CLEARANCE_M = .35


class GroundSupport:
    def __init__(self, xyz, plane, canvas, meters_per_pixel):
        self.plane = plane
        self.width, self.height = canvas
        self.scale = meters_per_pixel
        x, y, z = xyz.T
        heights = z - (x*plane[0] + y*plane[1] + plane[2])
        col = self.width*.5 - x/self.scale
        row = self.height*.5 + y/self.scale
        inside = (col >= 0) & (row >= 0) & (col < self.width) & (row < self.height)
        outside_vehicle = (abs(x) > 1.1) | (y < -2.7) | (y > 2.3)
        floor = inside & outside_vehicle & (abs(heights) <= FLOOR_BAND_M)
        observed = np.zeros((self.height,self.width),dtype=np.uint8)
        observed[row[floor].astype(int), col[floor].astype(int)] = 1
        radius = int(np.ceil(FLOOR_RADIUS_M/self.scale))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
        self.floor = cv2.dilate(observed,kernel)
        self.foreground = xyz[inside & outside_vehicle & (heights >= .20) & (heights <= 2.6)]

    def status(self, xy, camera, center, foreground_ranges):
        x, y = np.floor(xy).astype(int)
        if not (0 <= x < self.width and 0 <= y < self.height and self.floor[y,x] and camera.valid[y,x]):
            return "no_floor_return"
        rig_x = (self.width*.5-x-.5)*self.scale
        rig_y = (y+.5-self.height*.5)*self.scale
        rig_z = rig_x*self.plane[0] + rig_y*self.plane[1] + self.plane[2]
        ground_range = np.linalg.norm(np.array([rig_x,rig_y,rig_z])-center)
        col = int(camera.map_x[y,x]) // IMAGE_BIN_PX
        row = int(camera.map_y[y,x]) // IMAGE_BIN_PX
        if foreground_ranges[row,col] + FOREGROUND_CLEARANCE_M < ground_range:
            return "foreground_return"
        return "supported"


def image_foreground_ranges(points, col, row, valid, center, size):
    """Sparse foreground ranges, widened by one image cell for LiDAR sparsity."""
    width, height = size
    dims = ((height+IMAGE_BIN_PX-1)//IMAGE_BIN_PX,(width+IMAGE_BIN_PX-1)//IMAGE_BIN_PX)
    ranges = np.full(dims,np.inf,dtype=np.float32)
    indices = (row[valid].astype(int)//IMAGE_BIN_PX,col[valid].astype(int)//IMAGE_BIN_PX)
    np.minimum.at(ranges,indices,np.linalg.norm(points[valid]-center,axis=1))
    return cv2.erode(ranges,np.ones((3,3),np.uint8))
