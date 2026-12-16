"""Choose the nearest projected return in each image cell."""

import numpy as np


def nearest_image_cells(pixels, distance, width, cell_pixels):
    stride = (width+cell_pixels-1)//cell_pixels
    cells = (pixels[:, 1]//cell_pixels)*stride+pixels[:, 0]//cell_pixels
    order = np.lexsort((distance,cells))
    first = np.unique(cells[order],return_index=True)[1]
    return order[first]
