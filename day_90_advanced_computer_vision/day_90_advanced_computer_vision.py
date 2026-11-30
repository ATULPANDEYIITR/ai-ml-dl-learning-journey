#!/usr/bin/env python3
"""
Advanced Computer Vision: YOLO, Faster R-CNN, and Image Segmentation.

A self-contained educational implementation of:
- Bounding-box geometry and IoU
- YOLO-style grid-based detection and decoding
- Confidence filtering and Non-Maximum Suppression
- Faster R-CNN anchor generation and proposal selection
- Region of Interest (RoI) pooling
- Semantic segmentation metrics
- Connected-component instance segmentation
- Model evaluation and JSON reporting

Python 3.10+
Standard library only.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable, Optional, Sequence


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)
logger = logging.getLogger("advanced_cv")


# ============================================================
# 1. DOMAIN TYPES
# ============================================================

class DetectionModel(Enum):
    YOLO = "YOLO"
    FASTER_RCNN = "FASTER_RCNN"


class SegmentationType(Enum):
    SEMANTIC = "SEMANTIC"
    INSTANCE = "INSTANCE"


@dataclass(frozen=True)
class BoundingBox:
    """Bounding box in absolute image coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        values = (self.x1, self.y1, self.x2, self.y2)

        if not all(math.isfinite(v) for v in values):
            raise ValueError("Bounding-box coordinates must be finite.")

        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Bounding box must have positive dimensions.")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (
            (self.x1 + self.x2) / 2,
            (self.y1 + self.y2) / 2
        )

    def clip(self, width: int, height: int) -> Optional[BoundingBox]:
        """Clip a box to image boundaries."""

        x1 = max(0.0, min(float(width), self.x1))
        y1 = max(0.0, min(float(height), self.y1))
        x2 = max(0.0, min(float(width), self.x2))
        y2 = max(0.0, min(float(height), self.y2))

        if x2 <= x1 or y2 <= y1:
            return None

        return BoundingBox(x1, y1, x2, y2)


@dataclass(frozen=True)
class Detection:
    box: BoundingBox
    class_id: int
    confidence: float
    model: DetectionModel
    objectness: float = 1.0

    def __post_init__(self) -> None:
        if self.class_id < 0:
            raise ValueError("Class ID cannot be negative.")

        if not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")

        if not 0 <= self.objectness <= 1:
            raise ValueError("Objectness must be between 0 and 1.")


@dataclass
class EvaluationReport:
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float


# ============================================================
# 2. BOUNDING BOX GEOMETRY
# ============================================================

def intersection_area(a: BoundingBox, b: BoundingBox) -> float:
    width = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    height = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    return width * height


def calculate_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Intersection over Union."""

    intersection = intersection_area(a, b)
    union = a.area + b.area - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def calculate_giou(a: BoundingBox, b: BoundingBox) -> float:
    """Generalized IoU for localization quality analysis."""

    intersection = intersection_area(a, b)
    union = a.area + b.area - intersection

    if union <= 0:
        return 0.0

    enclosing_x1 = min(a.x1, b.x1)
    enclosing_y1 = min(a.y1, b.y1)
    enclosing_x2 = max(a.x2, b.x2)
    enclosing_y2 = max(a.y2, b.y2)

    enclosing_area = (
        (enclosing_x2 - enclosing_x1)
        * (enclosing_y2 - enclosing_y1)
    )

    return 1.0 - (union - intersection) / enclosing_area


# ============================================================
# 3. NON-MAXIMUM SUPPRESSION
# ============================================================

def non_maximum_suppression(
    detections: Sequence[Detection],
    iou_threshold: float = 0.5,
    max_detections: int = 100,
    class_agnostic: bool = False
) -> list[Detection]:
    """
    Greedy NMS.

    Keeps high-confidence detections and suppresses overlapping
    lower-confidence boxes.

    Time complexity: O(n^2) in the worst case.
    """

    if not 0 <= iou_threshold <= 1:
        raise ValueError("IoU threshold must be between 0 and 1.")

    if max_detections < 1:
        raise ValueError("max_detections must be positive.")

    groups: dict[int, list[Detection]] = {}

    for detection in detections:
        key = -1 if class_agnostic else detection.class_id
        groups.setdefault(key, []).append(detection)

    selected: list[Detection] = []

    for group in groups.values():
        candidates = sorted(
            group,
            key=lambda item: item.confidence,
            reverse=True
        )

        while candidates and len(selected) < max_detections:
            best = candidates.pop(0)
            selected.append(best)

            candidates = [
                candidate
                for candidate in candidates
                if calculate_iou(best.box, candidate.box) <= iou_threshold
            ]

        if len(selected) >= max_detections:
            break

    return sorted(
        selected,
        key=lambda item: item.confidence,
        reverse=True
    )


# ============================================================
# 4. YOLO OBJECT DETECTION
# ============================================================

def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)

    z = math.exp(value)
    return z / (1.0 + z)


def decode_yolo_prediction(
    prediction: Sequence[float],
    grid_x: int,
    grid_y: int,
    grid_size: int,
    image_width: int,
    image_height: int,
    anchors: Sequence[tuple[float, float]],
    confidence_threshold: float = 0.25
) -> list[Detection]:
    """
    Decode YOLO-style anchor predictions.

    Prediction format per anchor:
    tx, ty, tw, th, objectness_logit, class_0_logit, ...

    Center coordinates use the grid-relative sigmoid transform.
    Width and height use anchor-relative exponential transforms.
    """

    if grid_size <= 0 or image_width <= 0 or image_height <= 0:
        raise ValueError("Image and grid dimensions must be positive.")

    if not 0 <= confidence_threshold <= 1:
        raise ValueError("Invalid confidence threshold.")

    expected = len(anchors) * 5

    if len(prediction) < expected + len(anchors):
        raise ValueError("Prediction does not contain complete anchor data.")

    if not all(math.isfinite(float(v)) for v in prediction):
        raise ValueError("Prediction contains non-finite values.")

    results = []

    for index, (anchor_width, anchor_height) in enumerate(anchors):
        if anchor_width <= 0 or anchor_height <= 0:
            raise ValueError("Anchor dimensions must be positive.")

        offset = index * 5

        tx, ty, tw, th, objectness_logit = prediction[
            offset:offset + 5
        ]

        objectness = sigmoid(objectness_logit)

        class_logits = prediction[expected:]
        if not class_logits:
            continue

        probabilities = [sigmoid(v) for v in class_logits]
        class_id = max(
            range(len(probabilities)),
            key=probabilities.__getitem__
        )

        confidence = objectness * probabilities[class_id]

        if confidence < confidence_threshold:
            continue

        center_x = (
            grid_x + sigmoid(tx)
        ) / grid_size * image_width

        center_y = (
            grid_y + sigmoid(ty)
        ) / grid_size * image_height

        width = math.exp(max(-10, min(10, tw))) * anchor_width
        height = math.exp(max(-10, min(10, th))) * anchor_height

        box = BoundingBox(
            center_x - width / 2,
            center_y - height / 2,
            center_x + width / 2,
            center_y + height / 2
        ).clip(image_width, image_height)

        if box is None:
            continue

        results.append(
            Detection(
                box=box,
                class_id=class_id,
                confidence=confidence,
                model=DetectionModel.YOLO,
                objectness=objectness
            )
        )

    return results


class YOLODetector:
    """Inference post-processing for a YOLO-style detector."""

    def __init__(
        self,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 100
    ):
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections

    def process(
        self,
        detections: Sequence[Detection]
    ) -> list[Detection]:

        filtered = [
            item for item in detections
            if item.confidence >= self.confidence_threshold
            and item.model == DetectionModel.YOLO
        ]

        return non_maximum_suppression(
            filtered,
            self.iou_threshold,
            self.max_detections
        )


# ============================================================
# 5. FASTER R-CNN: REGION PROPOSAL NETWORK
# ============================================================

@dataclass(frozen=True)
class Anchor:
    box: BoundingBox
    feature_y: int
    feature_x: int
    anchor_id: int


def generate_anchors(
    feature_width: int,
    feature_height: int,
    stride: int,
    scales: Sequence[float],
    aspect_ratios: Sequence[float]
) -> list[Anchor]:
    """
    Generate RPN anchors.

    Aspect ratio = height / width.
    """

    if min(feature_width, feature_height, stride) <= 0:
        raise ValueError("Feature dimensions and stride must be positive.")

    if not scales or not aspect_ratios:
        raise ValueError("Scales and aspect ratios cannot be empty.")

    if any(s <= 0 for s in scales):
        raise ValueError("Anchor scales must be positive.")

    if any(r <= 0 for r in aspect_ratios):
        raise ValueError("Aspect ratios must be positive.")

    anchors = []
    anchor_id = 0

    for y in range(feature_height):
        for x in range(feature_width):
            center_x = (x + 0.5) * stride
            center_y = (y + 0.5) * stride

            for scale in scales:
                for ratio in aspect_ratios:
                    width = scale / math.sqrt(ratio)
                    height = scale * math.sqrt(ratio)

                    box = BoundingBox(
                        center_x - width / 2,
                        center_y - height / 2,
                        center_x + width / 2,
                        center_y + height / 2
                    )

                    anchors.append(
                        Anchor(box, y, x, anchor_id)
                    )

                    anchor_id += 1

    return anchors


def decode_box_regression(
    anchor: BoundingBox,
    delta: Sequence[float]
) -> BoundingBox:
    """Apply RPN bounding-box regression offsets."""

    if len(delta) != 4:
        raise ValueError("Regression requires four values.")

    dx, dy, dw, dh = delta

    if not all(math.isfinite(v) for v in delta):
        raise ValueError("Regression values must be finite.")

    anchor_cx, anchor_cy = anchor.center

    predicted_cx = anchor_cx + dx * anchor.width
    predicted_cy = anchor_cy + dy * anchor.height

    predicted_width = anchor.width * math.exp(
        max(-10, min(10, dw))
    )

    predicted_height = anchor.height * math.exp(
        max(-10, min(10, dh))
    )

    return BoundingBox(
        predicted_cx - predicted_width / 2,
        predicted_cy - predicted_height / 2,
        predicted_cx + predicted_width / 2,
        predicted_cy + predicted_height / 2
    )


@dataclass
class RegionProposal:
    box: BoundingBox
    objectness: float
    anchor_id: int


class RegionProposalNetwork:
    """
    Simplified RPN proposal selection.

    Neural-network feature extraction and learned RPN heads are
    represented by externally supplied objectness and regression
    predictions.
    """

    def __init__(
        self,
        pre_nms_limit: int = 600,
        post_nms_limit: int = 100,
        nms_threshold: float = 0.7
    ):
        if min(pre_nms_limit, post_nms_limit) < 1:
            raise ValueError("Proposal limits must be positive.")

        self.pre_nms_limit = pre_nms_limit
        self.post_nms_limit = post_nms_limit
        self.nms_threshold = nms_threshold

    def generate_proposals(
        self,
        anchors: Sequence[Anchor],
        objectness_scores: Sequence[float],
        regressions: Sequence[Sequence[float]],
        image_width: int,
        image_height: int
    ) -> list[RegionProposal]:

        if not (
            len(anchors)
            == len(objectness_scores)
            == len(regressions)
        ):
            raise ValueError("Anchor predictions have inconsistent lengths.")

        candidates = []

        for anchor, score, delta in zip(
            anchors,
            objectness_scores,
            regressions
        ):
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid RPN objectness score.")

            if score <= 0:
                continue

            box = decode_box_regression(anchor.box, delta)
            box = box.clip(image_width, image_height)

            if box is not None:
                candidates.append(
                    RegionProposal(box, score, anchor.anchor_id)
                )

        candidates.sort(
            key=lambda item: item.objectness,
            reverse=True
        )

        candidates = candidates[:self.pre_nms_limit]

        proposal_detections = [
            Detection(
                box=item.box,
                class_id=0,
                confidence=item.objectness,
                model=DetectionModel.FASTER_RCNN
            )
            for item in candidates
        ]

        selected = non_maximum_suppression(
            proposal_detections,
            self.nms_threshold,
            self.post_nms_limit,
            class_agnostic=True
        )

        by_box = {
            (
                item.box.x1,
                item.box.y1,
                item.box.x2,
                item.box.y2
            ): item
            for item in candidates
        }

        return [
            RegionProposal(
                item.box,
                item.confidence,
                by_box[
                    (
                        item.box.x1,
                        item.box.y1,
                        item.box.x2,
                        item.box.y2
                    )
                ].anchor_id
            )
            for item in selected
        ]


# ============================================================
# 6. REGION OF INTEREST POOLING
# ============================================================

def roi_max_pool(
    feature_map: Sequence[Sequence[float]],
    roi: BoundingBox,
    output_height: int,
    output_width: int
) -> list[list[float]]:
    """
    Max-pool a single-channel feature map inside an ROI.

    This is a simplified spatial ROI pooling operation.
    ROI coordinates are feature-map coordinates.
    """

    height = len(feature_map)

    if height == 0 or output_height <= 0 or output_width <= 0:
        raise ValueError("Invalid feature-map or output dimensions.")

    width = len(feature_map[0])

    if width == 0 or any(len(row) != width for row in feature_map):
        raise ValueError("Feature map must be rectangular.")

    x1 = max(0, min(width, math.floor(roi.x1)))
    y1 = max(0, min(height, math.floor(roi.y1)))
    x2 = max(0, min(width, math.ceil(roi.x2)))
    y2 = max(0, min(height, math.ceil(roi.y2)))

    if x2 <= x1 or y2 <= y1:
        raise ValueError("ROI does not intersect the feature map.")

    pooled = []

    for py in range(output_height):
        row = []

        for px in range(output_width):
            start_x = x1 + math.floor(px * (x2 - x1) / output_width)
            end_x = x1 + math.ceil((px + 1) * (x2 - x1) / output_width)

            start_y = y1 + math.floor(py * (y2 - y1) / output_height)
            end_y = y1 + math.ceil((py + 1) * (y2 - y1) / output_height)

            values = [
                feature_map[y][x]
                for y in range(start_y, min(end_y, y2))
                for x in range(start_x, min(end_x, x2))
            ]

            row.append(max(values) if values else 0.0)

        pooled.append(row)

    return pooled


# ============================================================
# 7. SEGMENTATION
# ============================================================

def confusion_matrix(
    ground_truth: Sequence[Sequence[int]],
    prediction: Sequence[Sequence[int]],
    num_classes: int
) -> list[list[int]]:
    """
    Construct a semantic segmentation confusion matrix.

    Rows represent ground-truth classes.
    Columns represent predicted classes.
    """

    if num_classes < 2:
        raise ValueError("At least two classes are required.")

    if len(ground_truth) != len(prediction):
        raise ValueError("Mask heights differ.")

    matrix = [
        [0 for _ in range(num_classes)]
        for _ in range(num_classes)
    ]

    for gt_row, pred_row in zip(ground_truth, prediction):
        if len(gt_row) != len(pred_row):
            raise ValueError("Mask widths differ.")

        for gt, pred in zip(gt_row, pred_row):
            if not 0 <= gt < num_classes:
                raise ValueError("Invalid ground-truth class.")

            if not 0 <= pred < num_classes:
                raise ValueError("Invalid predicted class.")

            matrix[gt][pred] += 1

    return matrix


def calculate_segmentation_metrics(
    matrix: Sequence[Sequence[int]]
) -> dict:
    """Calculate per-class IoU, Dice, precision and recall."""

    classes = len(matrix)

    if classes == 0 or any(len(row) != classes for row in matrix):
        raise ValueError("Confusion matrix must be square.")

    metrics = {}

    for class_id in range(classes):
        tp = matrix[class_id][class_id]

        fp = sum(matrix[row][class_id] for row in range(classes)) - tp
        fn = sum(matrix[class_id]) - tp

        union = tp + fp + fn

        iou = tp / union if union else 0.0

        dice_denominator = 2 * tp + fp + fn
        dice = (
            2 * tp / dice_denominator
            if dice_denominator else 0.0
        )

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        metrics[class_id] = {
            "iou": iou,
            "dice": dice,
            "precision": precision,
            "recall": recall
        }

    present_classes = [
        class_id
        for class_id in range(classes)
        if sum(matrix[class_id]) > 0
    ]

    mean_iou = (
        sum(metrics[c]["iou"] for c in present_classes)
        / len(present_classes)
        if present_classes else 0.0
    )

    return {
        "per_class": metrics,
        "mean_iou": mean_iou
    }


# ============================================================
# 8. INSTANCE SEGMENTATION
# ============================================================

def connected_components(
    binary_mask: Sequence[Sequence[int]]
) -> list[list[tuple[int, int]]]:
    """
    Extract connected foreground regions using 4-connectivity.

    Each returned component represents one connected instance.
    """

    height = len(binary_mask)

    if height == 0:
        return []

    width = len(binary_mask[0])

    if width == 0 or any(len(row) != width for row in binary_mask):
        raise ValueError("Mask must be rectangular.")

    if any(value not in (0, 1) for row in binary_mask for value in row):
        raise ValueError("Binary mask values must be 0 or 1.")

    visited = set()
    components = []

    for y in range(height):
        for x in range(width):
            if binary_mask[y][x] == 0 or (y, x) in visited:
                continue

            component = []
            stack = [(y, x)]
            visited.add((y, x))

            while stack:
                cy, cx = stack.pop()
                component.append((cy, cx))

                neighbors = (
                    (cy - 1, cx),
                    (cy + 1, cx),
                    (cy, cx - 1),
                    (cy, cx + 1)
                )

                for ny, nx in neighbors:
                    if (
                        0 <= ny < height
                        and 0 <= nx < width
                        and binary_mask[ny][nx] == 1
                        and (ny, nx) not in visited
                    ):
                        visited.add((ny, nx))
                        stack.append((ny, nx))

            components.append(component)

    return components


# ============================================================
# 9. DETECTION EVALUATION
# ============================================================

def evaluate_detections(
    predictions: Sequence[Detection],
    ground_truth: Sequence[Detection],
    iou_threshold: float = 0.5
) -> EvaluationReport:
    """
    One-to-one greedy matching by confidence and IoU.

    Each ground-truth box can match only one prediction.
    """

    ordered = sorted(
        predictions,
        key=lambda item: item.confidence,
        reverse=True
    )

    matched_ground_truth = set()
    tp = 0
    fp = 0

    for prediction in ordered:
        best_iou = 0.0
        best_index = None

        for index, target in enumerate(ground_truth):
            if index in matched_ground_truth:
                continue

            if prediction.class_id != target.class_id:
                continue

            iou = calculate_iou(prediction.box, target.box)

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if best_index is not None and best_iou >= iou_threshold:
            tp += 1
            matched_ground_truth.add(best_index)
        else:
            fp += 1

    fn = len(ground_truth) - tp

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return EvaluationReport(tp, fp, fn, precision, recall, f1)


# ============================================================
# 10. REPRODUCIBLE COMPUTER VISION PIPELINE
# ============================================================

@dataclass
class ImageAnalysis:
    image_id: str
    width: int
    height: int
    detections: list[Detection] = field(default_factory=list)
    segmentation_metrics: Optional[dict] = None


class ComputerVisionPipeline:

    def __init__(self):
        self.yolo = YOLODetector(
            confidence_threshold=0.25,
            iou_threshold=0.45
        )

        self.rpn = RegionProposalNetwork()

    def analyze_detections(
        self,
        image_id: str,
        width: int,
        height: int,
        raw_detections: Sequence[Detection]
    ) -> ImageAnalysis:

        if not image_id.strip():
            raise ValueError("Image ID cannot be empty.")

        if width <= 0 or height <= 0:
            raise ValueError("Invalid image dimensions.")

        clipped = []

        for item in raw_detections:
            box = item.box.clip(width, height)

            if box is None:
                continue

            clipped.append(
                Detection(
                    box,
                    item.class_id,
                    item.confidence,
                    item.model,
                    item.objectness
                )
            )

        yolo_results = self.yolo.process(clipped)

        return ImageAnalysis(
            image_id=image_id,
            width=width,
            height=height,
            detections=yolo_results
        )

    @staticmethod
    def export_json(
        analysis: ImageAnalysis,
        destination: str
    ) -> None:

        payload = {
            "image_id": analysis.image_id,
            "dimensions": {
                "width": analysis.width,
                "height": analysis.height
            },
            "detections": [
                {
                    "box": asdict(item.box),
                    "class_id": item.class_id,
                    "confidence": item.confidence,
                    "model": item.model.value
                }
                for item in analysis.detections
            ],
            "segmentation_metrics": analysis.segmentation_metrics
        }

        path = Path(destination)

        # Atomic replacement prevents readers from seeing partial JSON.
        temporary = path.with_suffix(path.suffix + ".tmp")

        try:
            temporary.write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8"
            )
            temporary.replace(path)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise


# ============================================================
# 11. EXECUTABLE VALIDATION SCENARIO
# ============================================================

def run_demo() -> None:

    logger.info("Starting advanced computer vision demonstration.")

    # YOLO-style detections.
    detections = [
        Detection(
            BoundingBox(20, 20, 150, 150),
            0,
            0.96,
            DetectionModel.YOLO
        ),
        Detection(
            BoundingBox(25, 25, 148, 148),
            0,
            0.78,
            DetectionModel.YOLO
        ),
        Detection(
            BoundingBox(200, 50, 300, 180),
            1,
            0.91,
            DetectionModel.YOLO
        )
    ]

    pipeline = ComputerVisionPipeline()

    analysis = pipeline.analyze_detections(
        "traffic_camera_001",
        640,
        480,
        detections
    )

    assert len(analysis.detections) == 2

    # Detection evaluation.
    ground_truth = [
        Detection(
            BoundingBox(20, 20, 150, 150),
            0,
            1.0,
            DetectionModel.YOLO
        ),
        Detection(
            BoundingBox(200, 50, 300, 180),
            1,
            1.0,
            DetectionModel.YOLO
        )
    ]

    report = evaluate_detections(
        analysis.detections,
        ground_truth
    )

    assert report.true_positives == 2

    # RPN anchor generation.
    anchors = generate_anchors(
        feature_width=4,
        feature_height=4,
        stride=16,
        scales=[32, 64],
        aspect_ratios=[0.5, 1.0, 2.0]
    )

    scores = [
        0.95 if index % 7 == 0 else 0.10
        for index in range(len(anchors))
    ]

    regressions = [
        (0.0, 0.0, 0.0, 0.0)
        for _ in anchors
    ]

    proposals = pipeline.rpn.generate_proposals(
        anchors,
        scores,
        regressions,
        640,
        480
    )

    assert len(proposals) <= 100

    # ROI pooling.
    feature_map = [
        [float(x + y) for x in range(8)]
        for y in range(8)
    ]

    pooled = roi_max_pool(
        feature_map,
        BoundingBox(1, 1, 7, 7),
        3,
        3
    )

    assert len(pooled) == 3
    assert len(pooled[0]) == 3

    # Semantic segmentation evaluation.
    ground_truth_mask = [
        [0, 0, 1, 1],
        [0, 1, 1, 1],
        [2, 2, 2, 0],
        [2, 2, 0, 0]
    ]

    predicted_mask = [
        [0, 0, 1, 1],
        [0, 1, 1, 0],
        [2, 2, 2, 0],
        [2, 0, 0, 0]
    ]

    matrix = confusion_matrix(
        ground_truth_mask,
        predicted_mask,
        3
    )

    segmentation = calculate_segmentation_metrics(matrix)

    analysis.segmentation_metrics = segmentation

    # Instance segmentation from binary connected components.
    binary_mask = [
        [0, 1, 1, 0, 0],
        [0, 1, 1, 0, 1],
        [0, 0, 0, 0, 1],
        [1, 1, 0, 0, 0]
    ]

    instances = connected_components(binary_mask)

    assert len(instances) == 3

    # YOLO prediction decoding.
    decoded = decode_yolo_prediction(
        prediction=[0.0, 0.0, 0.0, 0.0, 4.0, 4.0, -2.0],
        grid_x=2,
        grid_y=2,
        grid_size=13,
        image_width=416,
        image_height=416,
        anchors=[(40, 60)],
        confidence_threshold=0.25
    )

    assert len(decoded) == 1

    print("\nADVANCED COMPUTER VISION RESULTS")
    print("=" * 55)

    print("\nYOLO detections after NMS:")

    for detection in analysis.detections:
        print(
            f"Class={detection.class_id}, "
            f"Confidence={detection.confidence:.3f}, "
            f"Box={detection.box}"
        )

    print("\nDetection evaluation:")
    print(json.dumps(asdict(report), indent=2))

    print("\nFaster R-CNN:")
    print(f"Generated anchors: {len(anchors)}")
    print(f"Selected proposals: {len(proposals)}")
    print(f"ROI pooled dimensions: {len(pooled)} x {len(pooled[0])}")

    print("\nSemantic segmentation:")
    print(json.dumps(segmentation, indent=2))

    print("\nInstance segmentation:")
    print(f"Connected instances: {len(instances)}")

    print("\nYOLO decoded predictions:")
    print(f"Decoded boxes: {len(decoded)}")

    print("\nAll validation assertions passed.")


if __name__ == "__main__":
    run_demo()
