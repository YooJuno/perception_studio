"""Frame-local road inference. Takes only the current calibrated sensor pair."""
from functools import cached_property

import cv2
import numpy as np

if __package__:
    from .driving_road_geometry import project, fuse, road_surface
    from .driving_road_models import RoadNetworks, model_path, nchw, road_session
    from . import driving_road_text as sign_text
    from .driving_road_korean import sign_symbol
    from .driving_road_markings import lane_curves, crossing_bars, painted_segments
else:
    from driving_road_geometry import project, fuse, road_surface
    from driving_road_models import RoadNetworks, model_path, nchw, road_session
    import driving_road_text as sign_text
    from driving_road_korean import sign_symbol
    from driving_road_markings import lane_curves, crossing_bars, painted_segments


def forward_camera(frame, cameras):
    """Choose the most forward optical axis, without channel names or dataset rules."""
    best, score = None, .85
    for camera in cameras:
        stamp = camera["timestamp_ns"]
        if max(stamp, camera.get("source_timestamp_ns", stamp)) > frame["timestamp_ns"]:
            continue
        axis = frame["ego_from_lidar"][:3, :3] @ camera["T_camera_source"][2, :3]
        if axis[0] > score:
            best, score = camera, axis[0]
    return best


def ground_grid(scan, masks):
    """LiDAR ground returns and local height estimates for the camera projection."""
    road, lane = masks
    height, width = road.shape
    scale = np.array([width, height]) / scan.size
    pixels = np.minimum((scan.pixels * scale).astype(int), [width - 1, height - 1])
    mask = (road > 0) | (lane > 0)
    support = road_surface(scan.xyz, mask[pixels[:, 1], pixels[:, 0]])
    # Only interpolate inside a small neighbourhood of actual ground returns.
    # Reproject every candidate cell so that vehicle silhouettes remain holes.
    x, y, z = scan.xyz[support].T
    rows = np.floor((x - 2.) * 4).astype(int)
    cols = np.floor((y + 9.) * 10).astype(int).clip(0, 179)
    samples = np.zeros((168, 180, 2), np.float32)
    np.add.at(samples[:, :, 0], (rows, cols), z)
    np.add.at(samples[:, :, 1], (rows, cols), 1.)
    sums = cv2.boxFilter(samples, -1, (13, 11), normalize=False, borderType=cv2.BORDER_CONSTANT)
    # Bridge ring spacing only between measured patches of similar elevation
    # in the same lateral column. Never extend beyond the available support.
    supported = sums[:, :, 1] >= 3
    levels = sums[:, :, 0] / np.maximum(1., sums[:, :, 1])
    row = np.arange(len(levels))[:, None]
    before = np.maximum.accumulate(np.where(supported, row, -100), axis=0)
    after = np.minimum.accumulate(np.where(supported, row, 300)[::-1], axis=0)[::-1]
    i, j = np.where(~supported & (after - before <= 12))
    a, b = before[i, j], after[i, j]
    dz = levels[b, j] - levels[a, j]
    levels[i, j] = levels[a, j] + dz * (i - a) / (b - a)
    supported[i, j] = np.abs(dz) < .30
    return scan.xyz[support], np.where(supported, levels, np.nan)


def road_strips(scan, masks, levels=None):
    """Sample the image mask on locally supported ground. Output [x, right, left] in metres."""
    if levels is None:
        _, levels = ground_grid(scan, masks)
    road, lane = masks
    height, width = road.shape
    scale = np.array([width, height]) / scan.size
    mask = (road > 0) | (lane > 0)
    i, j = np.where(np.isfinite(levels))
    centres = np.column_stack((2.125 + i * .25, -8.95 + j * .1, levels[i, j]))
    q = (centres - scan.camera_origin) @ np.linalg.inv(scan.pixel_to_ego).T
    valid = q[:, 2] > .5
    uv = q[valid, :2] / q[valid, 2:] * scale
    inside = (uv >= 0.).all(axis=1) & (uv < (width, height)).all(axis=1)
    u, v = uv[inside].astype(int).T
    cells = np.zeros(levels.shape, np.uint8)
    cells[i[valid][inside], j[valid][inside]] = mask[v, u] + (lane[v, u] > 0).astype(np.uint8)

    def spans(binary):
        edges = np.diff(np.pad(binary.astype(np.int8), ((0, 0), (1, 1))), axis=1)
        row, begin = np.where(edges > 0)
        _, end = np.where(edges < 0)
        return np.column_stack((2. + row * .25, -9. + begin * .1, -9. + end * .1)).round(2).tolist()

    return spans(cells > 0), spans(cells == 2)


def access_mask(model, rgb, shape):
    """ACCESS Lab, IEEE T-IV 2026. The export returns logits for an RGB image stretched to 640x384."""
    pixels = cv2.resize(rgb, (640, 384)) / np.float32(255.)
    logits, = model.run(["modelOutput"], {"modelInput": nchw(pixels)})
    if logits.shape != (1, 1, 384, 640) or not np.isfinite(logits).all():
        raise ValueError("Invalid ACCESS Lab lane output")
    paint = (logits[0, 0] > np.log(.30/.70)).astype(np.uint8)
    return cv2.resize(paint, shape[::-1], interpolation=cv2.INTER_NEAREST)


class SignReader:
    """No history or track labels. Compare two crop margins on the current sign."""
    def __init__(self, folder, session, korean):
        self.korean = korean
        self.detector = session("text_v6")
        self.reader = session("ko" if korean else "ocr_v6")
        config = model_path(folder, "ko_alphabet" if korean else "v6_alphabet", download=True)
        self.alphabet = sign_text.vocabulary(config, korean=korean, v6=not korean)

    @staticmethod
    def readable(bounds):
        x, y, r, b = np.rint(bounds).astype(int)
        return r-x >= 20 and b-y >= 12

    def read(self, rgb, bounds):
        x, y, r, b = np.rint(bounds).astype(int)
        if self.korean:
            symbol = sign_symbol(rgb, bounds, self.reader, self.alphabet)
            if symbol:
                if symbol == "uturn":
                    return "유턴"
                return symbol.split(":")[1] + (" KM/H" if symbol.startswith("speed:") else "")
        pad = int(min(r-x, b-y)*.07)
        if pad < 1:
            return None
        args = (self.detector, self.reader, self.alphabet)
        if self.korean:
            expanded = [max(0, x-pad), max(0, y-pad), min(rgb.shape[1], r+pad), min(rgb.shape[0], b+pad)]
            words = sign_text.korean_words(rgb, bounds, *args)
            if words:
                repeated = sign_text.korean_words(rgb, expanded, *args)
                return next((word for word in words if word in repeated), None)
        else:
            text = sign_text.read(rgb, bounds, *args, margin=0., minimum=.95)
            if text and text == sign_text.read(rgb, bounds, *args, minimum=.95):
                return text
        return None


class LiveRoad:
    def __init__(self, folder, *, korean=False, access_lane=False, gpu=None):
        import onnxruntime as ort
        self.model = RoadNetworks(folder, threads=1, cones=True, korean=korean, download=True, gpu=gpu)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def session(name):
            return road_session(folder, name, opts, download=True, gpu=gpu)

        self.access_lane = access_lane
        self.lane = None
        self._make_reader = lambda: SignReader(folder, session, korean)
        if access_lane:
            try:
                self.lane = session("access_lane")
            except Exception as error:
                print(f"ACCESS Lab unavailable: {error}", flush=True)

    @cached_property
    def reader(self):
        try:
            return self._make_reader()
        except Exception as error:
            print(f"Sign reader unavailable: {error}", flush=True)
            return None

    def infer(self, frame, camera, bgr, points):
        if list(bgr.shape[1::-1]) != camera["image_size"]:
            raise ValueError("Road camera calibration mismatch")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        hits, masks = self.model.infer(rgb, lanes=True)
        lane_source = "yolop"
        if self.lane is not None:
            try:
                masks = masks[0], access_mask(self.lane, rgb, masks[0].shape)
                lane_source = "access"
            except Exception as error:
                print(f"ACCESS Lab failed: {error}", flush=True)
        scan = project(points, frame, camera)
        result = fuse(scan, hits, masks)
        # Filter ground markings before OCR. Prioritize larger signs with known depth.
        def priority(hit):
            x, y, r, b = hit["bounds"]
            return "range_m" in hit, (r-x)*(b-y)

        signs = (hit for hit in result["objects"] if hit["kind"] == "sign")
        ocr_unavailable = False
        try:
            for hit in sorted(signs, key=priority, reverse=True)[:4]:
                if not SignReader.readable(hit["bounds"]):
                    continue
                if self.reader is None:
                    ocr_unavailable = True
                    break
                text = self.reader.read(rgb, hit["bounds"])
                if text:
                    hit["live_reading"] = text
        except Exception as error:
            print(f"Sign reader failed: {error}", flush=True)
            ocr_unavailable = True
        ground, levels = ground_grid(scan, masks)
        surface, paint = road_strips(scan, masks, levels)
        bars = crossing_bars(bgr, scan, ground, surface)
        curves = painted_segments(lane_curves(paint, bars), scan, levels, bgr)
        return dict(result, type="RoadFrame", schema_version=1, scene=frame["scene"],
                    frame=frame["frame"], index=frame["index"], timestamp_ns=frame["timestamp_ns"],
                    camera=camera["camera_id"], camera_timestamp_ns=camera["timestamp_ns"],
                    image_size=camera["image_size"], point_count=len(points), lanes=True,
                    cached=False, available=True, surface=surface, paint_strips=paint,
                    lane_model=lane_source, lane_unavailable=self.access_lane and lane_source != "access",
                    ocr_unavailable=ocr_unavailable,
                    lane_curves=curves, crossing_bars=bars)
