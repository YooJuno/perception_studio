import base64
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tools.benchmark_pedestrian_detection import pairs_for_distance
from tools.driving_rfdetr import MASK_SIZE, decode, decode_road_boxes, mask_pixels
from tools.pedestrian_mask_detection import crop_requests


class PedestrianDetectionBenchmarkTests(TestCase):
    def test_rfdetr_camera_boxes_use_coco_ids_and_clip_to_the_image(self):
        boxes = np.zeros((1, 100, 4), dtype=np.float32)
        boxes[0, :4] = [[.125, .5, .5, .5], [.5, .5, .5, .5], [.5, .5, .5, .5], [.5, .5, 0., .5]]
        logits = np.full((1, 100, 91), -40., dtype=np.float32)
        logits[0, 0, 3] = 7.  # Car, partly outside the image.
        logits[0, 1, 1] = 6.  # Person.
        logits[0, 2, 4] = 8.  # Motorcycle wins this query and is outside the displayed classes.
        logits[0, 2, 3] = 7.
        logits[0, 3, 8] = 9.  # Degenerate truck box.
        car, person = decode_road_boxes(boxes, logits, (200, 100))
        self.assertEqual((car["class_name"], car["bbox_xyxy"]), ("car", [0., 25., 75., 75.]))
        self.assertEqual((person["class_name"], person["bbox_xyxy"]), ("person", [50., 25., 150., 75.]))

    def test_rfdetr_uses_coco_person_class_and_its_query_mask(self):
        boxes = np.zeros((1, 100, 4), dtype=np.float32)
        boxes[0, 4] = [.5, .5, .5, .5]
        logits = np.full((1, 100, 91), -40., dtype=np.float32)
        logits[0, 4, 1] = 6.
        logits[0, 3, 2] = 10.  # Bicycle is outside this experiment.
        masks = np.full((1, 100, MASK_SIZE, MASK_SIZE), -1., dtype=np.float32)
        masks[0, 4, :, :MASK_SIZE // 2] = 1.
        detection, = decode(boxes, logits, masks, (200, 100))
        self.assertEqual(detection["bbox_xyxy"], [50., 25., 150., 75.])
        np.testing.assert_array_equal(mask_pixels(detection, [[60., 40.], [145., 50.]], (200, 100)),
                                      [True, False])

    def test_pixels_outside_crop_do_not_inherit_the_border_mask(self):
        mask = np.ones((MASK_SIZE, MASK_SIZE), dtype="<f2")
        detection = dict(mask=base64.b64encode(mask.tobytes()), mask_origin=[10, 20], mask_size=[30, 40])
        points = [[9., 30.], [10., 20.], [39., 59.], [40., 59.], [20., 60.]]
        np.testing.assert_array_equal(mask_pixels(detection, points, (200, 100)),
                                      [False, True, True, False, False])

    def test_overlapping_crop_requests_share_the_camera_pass(self):
        native = [dict(class_name="pedestrian", confidence=.28, center=[15., 0., 0.]),
                  dict(class_name="pedestrian", confidence=.26, center=[15., .7, 0.])]
        frame = {"ego_from_lidar": np.eye(4)}
        camera = dict(camera_id="CAM_FRONT", image_size=(1600, 900))
        with patch("tools.pedestrian_mask_detection.image_box", side_effect=[
            np.array([800., 400., 820., 460.]), np.array([810., 400., 830., 460.]),
        ]):
            first, = crop_requests(frame, native, [], [camera], 2)
        self.assertEqual(first[2], native[0])

    def test_matching_maximizes_correct_boxes_before_minimizing_distance(self):
        targets = [dict(xy=[0., 0.]), dict(xy=[1.3, 0.])]
        boxes = [dict(center=[.5, 0., 0.]), dict(center=[-.8, 0., 0.])]
        self.assertEqual([(i, j) for i, j, _ in pairs_for_distance(targets, boxes, 1.)], [(0, 1), (1, 0)])
