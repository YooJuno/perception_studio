"""Studio image prompts for Meta's unmodified SAM 2.1 predictors."""

import cv2
import numpy as np

import meta_sam21_assets as assets


class MetaSam21Image:
    def __init__(self, directory, bgr):
        import torch

        assets.attach_source(directory)
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        torch.set_num_threads(4)
        self.inference_mode = torch.inference_mode
        self.model = build_sam2(assets.CONFIG, str(directory / assets.CHECKPOINT), device="cpu")
        self.predictor = SAM2ImagePredictor(self.model)
        self.generator = SAM2AutomaticMaskGenerator
        self.rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.encoded = False

    def predict(self, point, box=None):
        with self.inference_mode():
            if not self.encoded:
                self.predictor.set_image(self.rgb)
                self.encoded = True
            masks, scores, _ = self.predictor.predict(point_coords=np.asarray([point], dtype=np.float32),
                                                      point_labels=np.asarray([1], dtype=np.int32),
                                                      box=box, multimask_output=True)
        return [(masks[i].astype(np.uint8) * 255, float(scores[i]))
                for i in np.argsort(-scores, kind="stable") if np.isfinite(scores[i])]

    def refine(self, proposal):
        x, y, w, h = proposal["bounds"]
        masks = self.predict(proposal["seed"], np.float32([x, y, x+w-1, y+h-1]))
        height, width = self.rgb.shape[:2]
        pad = max(12, int(.18 * max(w, h)))
        left, top = max(0, x-pad), max(0, y-pad)
        right, bottom = min(width, x+w+pad), min(height, y+h+pad)
        return [left, top, right-left, bottom-top], [mask[top:bottom, left:right] for mask, _ in masks]

    def point_masks(self, point):
        for mask, score in self.predict(point):
            left, top, width, height = cv2.boundingRect(mask)
            if width and height:
                yield [left, top, width, height], mask[top:top+height, left:left+width], score

    def discover(self):
        with self.inference_mode():
            generator = self.generator(self.model, points_per_side=6, points_per_batch=8, pred_iou_thresh=.72)
            candidates = generator.generate(self.rgb)
        candidates.sort(key=lambda item: item["predicted_iou"], reverse=True)
        selected = [item for item in candidates if 32 <= item["area"] <= self.rgb.shape[0] * self.rgb.shape[1] * .28]
        for item in selected[:16]:
            mask = item["segmentation"].astype(np.uint8) * 255
            x, y, w, h = cv2.boundingRect(mask)
            if w and h:
                yield [x, y, w, h], mask[y:y+h, x:x+w]
