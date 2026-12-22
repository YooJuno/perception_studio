"""Recover a parked vehicle's ID from an unambiguous returning 3D observation."""
from collections import Counter, deque
from dataclasses import dataclass
from hashlib import sha256
from math import dist, exp
from pathlib import Path

import numpy as np

if __package__:
    from .fusion_association import bev_iou, vehicle_axis
else:
    from fusion_association import bev_iou, vehicle_axis


MEMORY_NS = 6_000_000_000
OBSERVATION_GAP_NS = 900_000_000
SAMPLE_INTERVAL_NS = 350_000_000
FOOTPRINT_SAMPLES = 5
HISTORY_NS = (FOOTPRINT_SAMPLES - 1) * OBSERVATION_GAP_NS
RECENT_OCCLUSION_NS = 1_500_000_000


def fingerprint():
    folder = Path(__file__).parent
    sources = (__file__, folder / "fusion_association.py", folder / "fusion_visibility.py")
    return sha256(b"\0".join(Path(source).read_bytes() for source in sources)).hexdigest()


def direct_vehicle(box):
    return (box["class_name"] in ("car", "truck", "bus") and box["confidence"] >= .50 and
            not box.get("frustum") and "sparse_probability" not in box)


def compact_footprint(observations):
    if len(observations) < 3 or observations[-1][0] - observations[0][0] < 850_000_000:
        return None
    boxes = [box for _, box in observations]
    if len({box["class_name"] for box in boxes}) != 1:
        return None
    centers = np.asarray([box["center"] for box in boxes])
    center = np.median(centers, axis=0)
    radius = np.linalg.norm(centers[:, :2] - center[:2], axis=1)
    if radius.max() > .6 or np.linalg.norm(centers[0, :2] - centers[-1, :2]) > .55:
        return None
    nearest = boxes[int(np.argmin(radius))]
    size = np.median([box["size"] for box in boxes], axis=0)
    return dict(nearest, center=center.tolist(), size=size.tolist())


def stationary_footprint(observations, *, consensus=False):
    footprint = compact_footprint(observations)
    if footprint is not None or not consensus or len(observations) < 4:
        return footprint

    samples = list(observations)
    latest = np.asarray(samples[-1][1]["center"])
    fits = []
    for i in range(len(samples)):
        inliers = samples[:i] + samples[i + 1:]
        candidate = compact_footprint(inliers)
        if candidate is None:
            continue
        delta = latest - candidate["center"]
        if np.linalg.norm(delta[:2]) > 1.10 or abs(delta[2]) > .60:
            continue
        stamps = np.asarray([stamp for stamp, _ in inliers], dtype=np.int64)
        centers = np.asarray([box["center"][:2] for _, box in inliers])
        # A slowly moving vehicle can fit a small footprint over a short interval.
        before, after = np.triu_indices(len(inliers), 1)
        elapsed = (stamps[after] - stamps[before]) * 1.e-9
        if np.any(elapsed <= 0.):
            continue
        slope = np.median((centers[after] - centers[before]) / elapsed[:, None], axis=0)
        if np.linalg.norm(slope) > .35:
            continue
        spread = float(np.linalg.norm(centers - np.asarray(candidate["center"][:2]), axis=1).mean())
        fits.append((spread, -int(stamps[-1]), i, candidate))
    return min(fits)[-1] if fits else None


def timed_samples(history):
    """Keep the latest scan and earlier evidence separated in sensor time."""
    selected = []
    for stamp, box in reversed(history):
        if selected and selected[-1][0] - stamp < SAMPLE_INTERVAL_NS:
            continue
        selected.append((stamp, box))
        if len(selected) == FOOTPRINT_SAMPLES:
            break
    return selected[::-1]


def footprint_blocked(sweep, footprint):
    return occluding_returns(sweep.check(footprint))


def occluding_returns(rays):
    return rays.blocked >= 6 and rays.blocked >= 3 * max(1, rays.surface) and rays.through <= 1


@dataclass
class ParkedConfidence:
    stamp: int
    score: float
    covered_s: float = 0.
    last_scan: tuple[int, float] | None = None

    def observe(self, stamp, rays):
        previous = self.last_scan
        self.last_scan = None
        if rays is None or rays.blocked < max(6, rays.surface) or rays.through > 1:
            return
        fraction = rays.blocked / (rays.blocked + rays.surface + rays.through)
        self.last_scan = stamp, fraction
        # Count only intervals bounded by adjacent observations, at their lower occlusion fraction.
        if previous is not None and 0 < stamp - previous[0] <= OBSERVATION_GAP_NS:
            self.covered_s += (stamp - previous[0]) * 1.e-9 * min(fraction, previous[1])

    def prior(self, stamp):
        elapsed = (stamp - self.stamp) * 1.e-9
        covered = min(elapsed, self.covered_s)
        # Even a fully occluded footprint loses confidence over the archive's lifetime.
        effective = elapsed - covered + covered / (MEMORY_NS * 1.e-9)
        return self.score * exp(-effective)


@dataclass
class ParkedVehicle:
    track: object
    footprint: dict
    free_scans: int = 0
    blocked_at: int | None = None
    confidence: ParkedConfidence | None = None


@dataclass
class PartialVehicle:
    vehicle: ParkedVehicle
    anchored_at: int
    first_partial_at: int
    repeated: bool = False
    blocked: bool = False


def check_hidden_vehicle(vehicle, sweep):
    if dist(vehicle.footprint["center"], sweep.origin) > 45.:
        vehicle.free_scans = 0
        return None
    rays = sweep.check(vehicle.footprint)
    free = rays.through >= 6 and rays.through >= 3 * max(1, rays.surface) and rays.through >= rays.blocked
    vehicle.free_scans = vehicle.free_scans + 1 if free else 0
    return rays


def has_measured_neighbor(box, tracks):
    return any(other.box["class_name"] == box["class_name"] and
               dist(other.box["center"][:2], box["center"][:2]) < 1.35 for other in tracks)


class StationaryVehicleMemory:
    """Keep measured footprints separately from the live prediction lifetime."""

    def __init__(self, *, consensus=False, occluded_return=False, time_history=False, ownership_guard=False,
                 partial_support=False, weak_return=False, occlusion_confidence=False):
        self.history = {}
        self.parked = {}
        self.partial_parked = {}
        self.recovered = 0
        self.consensus = consensus
        self.occluded_return = occluded_return
        self.time_history = time_history
        self.ownership_guard = ownership_guard
        self.partial_support = partial_support
        self.weak_return = weak_return
        self.occlusion_confidence = occlusion_confidence

    def forget(self, identity):
        self.parked.pop(identity, None)
        self.history.pop(identity, None)

    def remember(self, live, stamp, visibility):
        for identity in tuple(self.history):
            if stamp - self.history[identity][-1][0] > MEMORY_NS:
                self.forget(identity)
        for identity in tuple(self.partial_parked):
            if stamp - self.partial_parked[identity].anchored_at > MEMORY_NS:
                del self.partial_parked[identity]
        measured = {track.identity: track for track in live if track.last_lidar == stamp and track.confirmed}
        for identity, track in measured.items():
            parked = self.parked.pop(identity, None)
            recent = self.history.get(identity)
            if parked is not None and track.awaits_direct_after_weak_return():
                # A partial return revives the track while the footprint keeps its original lifetime.
                if parked.confidence is not None:
                    parked.confidence.observe(stamp, None)
                self.parked[identity] = parked
                continue
            if self.partial_support:
                self.observe_partial(track, parked, recent, stamp, visibility)
            if not direct_vehicle(track.box):
                if self.keep_weak_footprint(parked, recent, stamp, track.box, visibility):
                    parked.free_scans = 0
                    if parked.confidence is not None:
                        parked.confidence.observe(stamp, None)
                    self.parked[identity] = parked
                    self.partial_parked.pop(identity, None)
                    continue
                self.history.pop(identity, None)
                continue
            history = self.history.setdefault(identity, deque(maxlen=None if self.time_history else FOOTPRINT_SAMPLES))
            if history and stamp - history[-1][0] > OBSERVATION_GAP_NS:
                history.clear()
            history.append((stamp, track.box))
            while stamp - history[0][0] > HISTORY_NS:
                history.popleft()
            samples = timed_samples(history) if self.time_history else history
            footprint = stationary_footprint(samples, consensus=self.consensus)
            if footprint is not None:
                confidence = (ParkedConfidence(stamp, track.evidence.score) if self.occlusion_confidence else None)
                self.parked[identity] = ParkedVehicle(track, footprint, confidence=confidence)
                self.partial_parked.pop(identity, None)
        hidden = self.parked.keys() - measured.keys()
        partial_hidden = self.partial_parked.keys() - measured.keys()
        if not (hidden or partial_hidden):
            return
        if visibility is None:
            if self.occlusion_confidence:
                for identity in hidden:
                    confidence = self.parked[identity].confidence
                    if confidence is not None:
                        confidence.observe(stamp, None)
                for identity in partial_hidden:
                    confidence = self.partial_parked[identity].vehicle.confidence
                    if confidence is not None:
                        confidence.observe(stamp, None)
            return
        sweep = visibility()
        living = {track.identity for track in live} if self.occlusion_confidence else ()
        for identity in hidden:
            vehicle = self.parked[identity]
            rays = check_hidden_vehicle(vehicle, sweep)
            confidence = vehicle.confidence
            if confidence is not None:
                confidence.observe(stamp, rays)
                if (identity in living and vehicle.track.last_lidar == confidence.stamp and
                        confidence.last_scan is not None and confidence.covered_s > 0.):
                    vehicle.track.use_occlusion_prior(confidence.prior(stamp), confidence.covered_s)
            if self.weak_return and rays is not None and occluding_returns(rays):
                vehicle.blocked_at = stamp
            if vehicle.free_scans >= 2:
                self.forget(identity)
        for identity in partial_hidden:
            partial = self.partial_parked[identity]
            rays = check_hidden_vehicle(partial.vehicle, sweep)
            if partial.vehicle.confidence is not None:
                partial.vehicle.confidence.observe(stamp, rays)
            if partial.vehicle.free_scans >= 2:
                del self.partial_parked[identity]
            elif rays is not None and partial.repeated and occluding_returns(rays):
                partial.blocked = True

    def observe_partial(self, track, parked, history, stamp, visibility):
        partial = self.partial_parked.pop(track.identity, None)
        if parked is not None and history:
            partial = PartialVehicle(ParkedVehicle(track, parked.footprint, confidence=parked.confidence),
                                     history[-1][0], stamp)
        if partial is None or not holds_partial_footprint(partial, stamp, track.box, visibility):
            return
        partial.repeated = stamp - partial.first_partial_at >= SAMPLE_INTERVAL_NS
        partial.blocked = False
        partial.vehicle.free_scans = 0
        if partial.vehicle.confidence is not None:
            partial.vehicle.confidence.observe(stamp, None)
        self.partial_parked[track.identity] = partial

    def keep_weak_footprint(self, parked, history, stamp, box, visibility):
        # Keep the footprint fixed through a weak update when LiDAR rays show
        # that the previous location is occluded.
        return (self.ownership_guard and visibility is not None and parked is not None and bool(history) and
                stamp - history[-1][0] <= OBSERVATION_GAP_NS and
                box["class_name"] == parked.footprint["class_name"] and
                not box.get("frustum") and "sparse_probability" not in box and
                dist(box["center"], parked.footprint["center"]) <= 1.15 and
                footprint_blocked(visibility(), parked.footprint))

    def motion_envelope(self, track):
        if not self.ownership_guard or (parked := self.parked.get(track.identity)) is None:
            return None
        elapsed = (track.stamp - self.history[track.identity][-1][0]) * 1.e-9
        if not .85 <= elapsed <= 2.:
            return None
        # Allow 1 m of cuboid error plus departure from rest at 4 m/s².
        return parked.footprint, 1. + 2. * elapsed**2

    def reconnect(self, live, stamp, births, visibility=None):
        candidates = [(i, box, vehicle_axis(box)) for i, box in enumerate(births) if direct_vehicle(box)]
        if not candidates or not (self.parked or self.partial_parked):
            return births
        measured = [track for track in live if track.last_lidar == stamp]
        links = []
        for vehicle in self.parked.values():
            track, old = vehicle.track, vehicle.footprint
            age = stamp - track.last_lidar
            axis = vehicle_axis(old)
            if not 1_500_000_000 <= age <= MEMORY_NS or axis is None:
                continue
            if (track.awaits_direct_after_weak_return() and
                    stamp - self.history[track.identity][-1][0] > MEMORY_NS):
                continue
            for j, box, heading in candidates:
                if box["class_name"] != old["class_name"] or heading is None or abs(axis @ heading) < .93:
                    continue
                delta = np.subtract(box["center"], old["center"])
                distance = np.linalg.norm(delta[:2])
                size_error = np.max(np.abs(np.log(np.divide(box["size"], old["size"]))))
                if abs(delta[2]) > .48 or size_error > .25:
                    continue
                lateral = abs(delta[0] * axis[1] - delta[1] * axis[0])
                overlap = bev_iou(old, box)
                occluded = distance > 1.05 or lateral > .50 or overlap < .45
                if occluded and (not self.occluded_return or visibility is None or age > 2_500_000_000 or
                                 distance > 1.30 or lateral > .85 or overlap < .25 or
                                 not occluded_footprint_return(visibility, old, track.box, box, heading)):
                    continue
                if has_measured_neighbor(box, measured):
                    continue
                evidence = dict(gap_s=age * 1.e-9, residual_m=float(distance))
                if occluded:
                    evidence["occlusion_supported"] = True
                links.append((track, j, evidence))
        covered = {j for _, j, _ in links}
        linked = self.apply_links(live, stamp, births, links, visibility)
        if visibility is not None and self.partial_parked:
            remaining = [candidate for candidate in candidates if candidate[0] not in covered]
            measured = [track for track in live if track.last_lidar == stamp]
            links = self.height_links(stamp, remaining, measured, visibility)
            linked.update(self.apply_links(live, stamp, births, links, visibility))
        self.recovered += len(linked)
        return [box for j, box in enumerate(births) if j not in linked]

    def reconnect_weak(self, live, stamp, boxes, visibility):
        if visibility is None or not boxes or not self.parked:
            return
        candidates = [(j, box, vehicle_axis(box)) for j, box in enumerate(boxes)
                      if .22 <= box["confidence"] < .35 and "sparse_probability" not in box]
        measured = [track.box for track in live if track.last_lidar == stamp and
                    track.box["class_name"] in ("car", "truck", "bus")]
        links = []
        for vehicle in self.parked.values():
            track, footprint = vehicle.track, vehicle.footprint
            age = stamp - track.last_lidar
            axis = vehicle_axis(footprint)
            if (axis is None or not 1_600_000_000 <= age <= MEMORY_NS or vehicle.free_scans or
                    track.awaits_direct_after_weak_return() or
                    vehicle.blocked_at is None or stamp - vehicle.blocked_at > RECENT_OCCLUSION_NS):
                continue
            for j, box, heading in candidates:
                if box["class_name"] != footprint["class_name"] or heading is None or abs(axis @ heading) < .96:
                    continue
                dx, dy, dz = np.subtract(box["center"], footprint["center"])
                distance = dist(box["center"][:2], footprint["center"][:2])
                if (distance > 1.05 or abs(dz) > .35 or abs(dx * axis[1] - dy * axis[0]) > .65 or
                        np.max(np.abs(np.log(np.divide(box["size"], footprint["size"])))) > .18 or
                        bev_iou(footprint, box) < .50):
                    continue
                if any(dist(box["center"][:2], other["center"][:2]) < 1.35 or bev_iou(box, other) > .15
                       for other in measured):
                    continue
                sweep = visibility()
                if dist(footprint["center"], sweep.origin) > 45.:
                    continue
                old_rays, new_rays = sweep.check(footprint), sweep.check(box)
                if min(old_rays.surface, new_rays.surface) < 8 or max(old_rays.through, new_rays.through) > 1:
                    continue
                shared = sweep.shared_surface_returns(footprint, box)
                if shared >= 8:
                    support = dict(score=box["confidence"], shared_returns=shared)
                    links.append((track, j, dict(gap_s=age * 1.e-9, residual_m=distance, weak_support=support)))
        self.recovered += len(self.apply_links(live, stamp, boxes, links, visibility))

    def height_links(self, stamp, candidates, measured, visibility):
        links = []
        for partial in self.partial_parked.values():
            track, old = partial.vehicle.track, partial.vehicle.footprint
            age = stamp - track.last_lidar
            axis = vehicle_axis(old)
            if not partial.blocked or not 1_500_000_000 <= age <= MEMORY_NS or axis is None:
                continue
            for j, box, heading in candidates:
                if (box["class_name"] != old["class_name"] or box["confidence"] < .70 or
                        heading is None or abs(axis @ heading) < .97):
                    continue
                dx, dy, dz = np.subtract(box["center"], old["center"])
                distance = dist(box["center"][:2], old["center"][:2])
                height = abs(dz)
                if (distance > .55 or abs(dx * axis[1] - dy * axis[0]) > .40 or bev_iou(old, box) < .65 or
                        not .48 < height <= min(.65, .4 * min(old["size"][2], box["size"][2])) or
                        np.max(np.abs(np.log(np.divide(box["size"], old["size"])))) > .18 or
                        has_measured_neighbor(box, measured)):
                    continue
                shared = confirmed_height_returns(visibility(), old, box)
                if shared >= 4:
                    support = dict(shift_m=float(height), shared_returns=shared)
                    links.append((track, j, dict(gap_s=age * 1.e-9, residual_m=distance, height_support=support)))
        return links


    def apply_links(self, live, stamp, births, links, visibility):
        tracks = Counter(track.identity for track, _, _ in links)
        detections = Counter(j for _, j, _ in links)
        linked = set()
        for track, j, evidence in links:
            if tracks[track.identity] != 1 or detections[j] != 1:
                continue
            track.predict(stamp)
            if self.occlusion_confidence and visibility is not None:
                self.restore_confidence(track, stamp, births[j], evidence, visibility)
            track.reanchor_lidar(births[j])
            track.stationary_relink = stamp, evidence
            if track not in live:
                live.append(track)
            linked.add(j)
        return linked

    def restore_confidence(self, track, stamp, box, evidence, visibility):
        if "height_support" in evidence:
            vehicle = self.partial_parked[track.identity].vehicle
        else:
            vehicle = self.parked[track.identity]
        confidence = vehicle.confidence
        if confidence is None or confidence.covered_s == 0.:
            return
        if ("height_support" in evidence or "weak_support" in evidence or
                visibility().shared_surface_returns(vehicle.footprint, box) >= 4):
            track.use_occlusion_prior(confidence.prior(stamp), confidence.covered_s)


def holds_partial_footprint(partial, stamp, box, visibility):
    """Preserve a stationary footprint when two cuboids share actual body returns."""
    old = partial.vehicle.footprint
    if (visibility is None or stamp - partial.anchored_at > 1_650_000_000 or
            box["class_name"] != old["class_name"] or box.get("frustum") or "sparse_probability" in box):
        return False
    offset = np.subtract(box["center"], old["center"])
    first, second = vehicle_axis(old), vehicle_axis(box)
    if first is None or second is None or np.linalg.norm(offset[:2]) > 1. or abs(offset[2]) > .45:
        return False
    heading = abs(first @ second)
    if heading < .75 or (heading >= .92 and direct_vehicle(box)) or bev_iou(old, box) < .30:
        return False
    sweep = visibility()
    observed = sweep.check(old)
    return observed.surface >= 3 and observed.through <= 1 and sweep.shared_body_returns(old, box) >= 4


def confirmed_height_returns(sweep, footprint, box):
    """Check the archived footprint at the returning detection's measured height."""
    observed = sweep.check(box)
    if observed.surface < 6 or observed.through > 1 or sweep.check(footprint).through > 1:
        return 0
    shifted = dict(footprint, center=[*footprint["center"][:2], box["center"][2]])
    if sweep.check(shifted).through > 1:
        return 0
    return sweep.shared_surface_returns(shifted, box)


def occluded_footprint_return(visibility, footprint, last, box, heading):
    """Allow a shifted return only near the last direct observation and behind a measured occluder."""
    axis = vehicle_axis(last)
    delta = np.subtract(box["center"], last["center"])
    if (box["confidence"] < .70 or not direct_vehicle(last) or axis is None or abs(axis @ heading) < .96 or
            np.linalg.norm(delta[:2]) > .68 or abs(delta[2]) > .35 or bev_iou(last, box) < .45):
        return False
    sweep = visibility()
    if not footprint_blocked(sweep, footprint):
        return False
    current = sweep.check(box)
    return 0 < current.surface and current.through <= current.surface
