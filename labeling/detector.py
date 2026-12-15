from ultralytics import YOLO


def overlap(a, b):
    """Intersection over union of two boxes [x1, y1, x2, y2]."""
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


class HandDetector:
    """Finds hands in an image with WiLoR's YOLO hand detector."""

    def __init__(self, weights_path, min_confidence=0.3, max_overlap=0.5, min_box_size=60, device="cpu"):
        self.model = YOLO(weights_path).to(device)
        self.min_confidence = min_confidence
        self.max_overlap = max_overlap
        self.min_box_size = min_box_size  # pixels, shorter box side: hands of people in the background are smaller

    def detect(self, image):
        """image: (H, W, 3) BGR uint8 array, as read by OpenCV."""
        result = self.model(image, conf=self.min_confidence, verbose=False)[0]
        boxes = result.boxes.xyxy.tolist()        # [[x1, y1, x2, y2], ...] in pixels
        confidences = result.boxes.conf.tolist()  # [0.91, 0.47, ...]
        sides = ["right" if c == 1 else "left" for c in result.boxes.cls.tolist()]

        hands = {}
        for box, confidence, side in zip(boxes, confidences, sides):
            if min(box[2] - box[0], box[3] - box[1]) < self.min_box_size:
                continue
            if side not in hands or confidence > hands[side]["confidence"]:
                hands[side] = {"box": box, "confidence": confidence}
        if len(hands) == 2 and overlap(hands["left"]["box"], hands["right"]["box"]) > self.max_overlap:
            return {}  # both boxes on the same hands: keypoints would mix them up, so skip this camera
        return hands
