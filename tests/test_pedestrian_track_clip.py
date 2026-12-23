import unittest

import numpy as np

from tools.pedestrian_track_clip import Observation, associate, infer_track, link_cost


def sighting(time, x, feature, *, channel="CAM_FRONT", identity="", candidate=None):
    return Observation(time, np.array([x, 0., 0.]), {"size": [.62, .58, 1.68]},
                       {channel: (30., 60., 80., 160.)}, identity, candidate,
                       [] if feature is None else [np.array(feature)])


class PedestrianTrackClipTests(unittest.TestCase):
    def test_crossing_with_one_missing_capture_and_camera_handoff(self):
        anchor = sighting(0., -.7, (1., 0.))
        nearer_pedestrian = sighting(.5, -.5, (0., 1.))
        across_camera = sighting(1., .72, (.9, .44), channel="CAM_FRONT_RIGHT", identity="walker")
        states = associate(anchor, [[nearer_pedestrian], [across_camera]])
        self.assertEqual(states, [(None, "no_observation"), (across_camera, "")])
        self.assertEqual(associate(anchor, [[nearer_pedestrian], [across_camera]], use_appearance=False),
                         [(nearer_pedestrian, ""), (None, "no_observation")])

    def test_close_competitors_remain_flagged(self):
        anchor = sighting(0., 0., (1., 0.))
        first = sighting(.5, .3, (.9, .44), identity="first")
        second = sighting(.5, -.3, (.9, .44), identity="second")
        self.assertEqual(associate(anchor, [[first, second]]), [(None, "ambiguous_identity")])

    def test_conflicting_existing_ids_do_not_get_joined(self):
        anchor = sighting(0., 0., (1., 0.))
        before = sighting(-.5, -.3, (1., 0.), identity="first")
        after = sighting(.5, .3, (1., 0.), identity="second")
        states, linked = infer_track(anchor, {1: [before], 2: [anchor], 3: [after]}, 2)
        self.assertEqual(linked, "")
        self.assertEqual(states[2], (anchor, ""))
        self.assertEqual(states[1], (None, "conflicting_track_ids"))
        self.assertEqual(states[3], (None, "conflicting_track_ids"))

    def test_weak_first_camera_handoff_fails(self):
        anchor = sighting(0., 0., (1., 0.))
        other_view = sighting(.5, .25, (.69, .72), channel="CAM_FRONT_RIGHT")
        self.assertIsNone(link_cost([anchor], other_view))
        self.assertIsNone(link_cost([anchor], other_view, use_appearance=False))
