"""Image-mode adapter for the upstream quantized SAM 2.1 Tiny ONNX export."""

import cv2
import numpy as np

_SIZE = 1024


class Sam21Image:
    def __init__(self, runtime, options, directory, bgr):
        providers = ["CPUExecutionProvider"]
        encoder = runtime.InferenceSession(str(directory / "vision_encoder_quantized.onnx"),
                                           sess_options=options, providers=providers)
        self.decoder = runtime.InferenceSession(str(directory / "prompt_encoder_mask_decoder_quantized.onnx"),
                                                sess_options=options, providers=providers)
        rgb = cv2.cvtColor(cv2.resize(bgr, (_SIZE, _SIZE), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        image = rgb.astype(np.float32) / np.float32(255)
        image = (image - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        values = encoder.run(None, {"pixel_values": np.ascontiguousarray(image.transpose(2, 0, 1)[None])})
        self.embeddings = {f"image_embeddings.{i}": embedding for i, embedding in enumerate(values)}
        self.height, self.width = bgr.shape[:2]
        self.scale = np.float32([_SIZE / self.width, _SIZE / self.height])

    def predict(self, point, box=None):
        inputs = {
            **self.embeddings,
            "input_points": np.float32([[[point]]]) * self.scale,
            "input_labels": np.ones((1, 1, 1), np.int64),
            "input_boxes": (np.float32([[box]]) * np.tile(self.scale, 2) if box is not None
                            else np.empty((1, 0, 4), np.float32)),
        }
        scores, masks, present = self.decoder.run(["iou_scores", "pred_masks", "object_score_logits"], inputs)
        return scores[0, 0], masks[0, 0], float(present[0, 0, 0])

    def refine(self, proposal):
        x, y, w, h = proposal["bounds"]
        scores, logits, _ = self.predict(proposal["seed"], [x, y, x+w-1, y+h-1])
        pad = max(12, int(.18 * max(w, h)))
        l, t = max(0, x-pad), max(0, y-pad)
        r, b = min(self.width, x+w+pad), min(self.height, y+h+pad)
        masks = [(cv2.resize(logits[i], (self.width, self.height))[t:b, l:r] > 0).astype(np.uint8) * 255
                 for i in np.argsort(scores)[::-1]]
        return [l, t, r-l, b-t], masks

    def point_masks(self, point):
        x, y = point
        if not 0 <= x < self.width or not 0 <= y < self.height:
            raise ValueError("Prompt pixel is outside the image")
        scores, logits, present = self.predict(point)
        if present <= 0:
            return
        for index in np.argsort(-scores, kind="stable"):
            if not np.isfinite(scores[index]):
                continue
            mask = (cv2.resize(logits[index], (self.width, self.height)) > 0).astype(np.uint8)
            left, top, width, height = cv2.boundingRect(mask)
            if width and height:
                yield [left, top, width, height], mask[top:top+height, left:left+width] * 255, float(scores[index])

    def discover(self):
        """Image-grid prompts for clutter whose depth components merge."""
        proposed = []
        for y in np.linspace(.1, .9, 6) * self.height:
            for x in np.linspace(.1, .9, 6) * self.width:
                scores, logits, present = self.predict([x, y])
                if present <= 0:
                    continue
                best = int(np.argmax(scores))
                mask = logits[best] > 0
                area = np.count_nonzero(mask)
                if scores[best] < .72 or not 32 <= area <= mask.size * .28:
                    continue
                proposed.append((float(scores[best]), mask))
        proposed.sort(key=lambda record: record[0], reverse=True)
        kept = []
        for _, mask in proposed:
            if any(np.count_nonzero(mask & other) / np.count_nonzero(mask | other) > .62 for other in kept):
                continue
            kept.append(mask)
            if len(kept) == 16:
                break
        for mask in kept:
            full = cv2.resize(mask.astype(np.uint8), (self.width, self.height), interpolation=cv2.INTER_NEAREST)
            x, y, w, h = cv2.boundingRect(full)
            yield [x, y, w, h], full[y:y+h, x:x+w] * 255
