import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.Predicate;
import java.util.stream.Collectors;

/*
 * Advanced Computer Vision: Enterprise Detection and Segmentation.
 *
 * Java 17 implementation:
 * - Immutable domain records
 * - YOLO prediction decoding
 * - Non-Maximum Suppression
 * - Faster R-CNN anchor generation
 * - Region Proposal Network
 * - Bounding-box regression
 * - Detection evaluation
 * - Semantic segmentation metrics
 * - Instance segmentation
 * - Model policies
 * - Pipeline state management
 * - Enterprise validation
 *
 * Compile:
 * javac AdvancedComputerVision.java
 *
 * Run:
 * java AdvancedComputerVision
 */

public class AdvancedComputerVision {

    // ========================================================
    // 1. DOMAIN ENUMS
    // ========================================================

    enum ModelType {
        YOLO,
        FASTER_RCNN
    }

    enum PipelineState {
        CREATED,
        VALIDATING,
        DETECTING,
        SEGMENTING,
        EVALUATING,
        COMPLETED,
        FAILED
    }

    enum SegmentationMode {
        SEMANTIC,
        INSTANCE
    }

    // ========================================================
    // 2. DOMAIN EXCEPTIONS
    // ========================================================

    static class VisionException extends RuntimeException {
        VisionException(String message) {
            super(message);
        }

        VisionException(String message, Throwable cause) {
            super(message, cause);
        }
    }

    static class ValidationException extends VisionException {
        ValidationException(String message) {
            super(message);
        }
    }

    static class PipelineException extends VisionException {
        PipelineException(String message) {
            super(message);
        }
    }

    // ========================================================
    // 3. IMMUTABLE DOMAIN TYPES
    // ========================================================

    record BoundingBox(
        double x1,
        double y1,
        double x2,
        double y2
    ) {
        BoundingBox {
            if (
                !Double.isFinite(x1) ||
                !Double.isFinite(y1) ||
                !Double.isFinite(x2) ||
                !Double.isFinite(y2)
            ) {
                throw new ValidationException(
                    "Bounding-box coordinates must be finite."
                );
            }

            if (x2 <= x1 || y2 <= y1) {
                throw new ValidationException(
                    "Bounding box must have positive dimensions."
                );
            }
        }

        double width() {
            return x2 - x1;
        }

        double height() {
            return y2 - y1;
        }

        double area() {
            return width() * height();
        }

        double centerX() {
            return (x1 + x2) / 2;
        }

        double centerY() {
            return (y1 + y2) / 2;
        }

        BoundingBox clip(int imageWidth, int imageHeight) {
            double nx1 = Math.max(0, x1);
            double ny1 = Math.max(0, y1);
            double nx2 = Math.min(imageWidth, x2);
            double ny2 = Math.min(imageHeight, y2);

            if (nx2 <= nx1 || ny2 <= ny1) {
                return null;
            }

            return new BoundingBox(nx1, ny1, nx2, ny2);
        }
    }

    record Detection(
        BoundingBox box,
        int classId,
        double confidence,
        ModelType model,
        double objectness
    ) {
        Detection {
            Objects.requireNonNull(box);
            Objects.requireNonNull(model);

            if (classId < 0) {
                throw new ValidationException("Invalid class ID.");
            }

            validateProbability(confidence, "confidence");
            validateProbability(objectness, "objectness");
        }
    }

    record Anchor(
        BoundingBox box,
        int id,
        int featureX,
        int featureY
    ) {}

    record Proposal(
        BoundingBox box,
        double score,
        int anchorId
    ) {}

    record Evaluation(
        int truePositives,
        int falsePositives,
        int falseNegatives,
        double precision,
        double recall,
        double f1
    ) {}

    record SegmentationReport(
        long[][] confusionMatrix,
        List<Double> iou,
        List<Double> dice,
        double meanIoU
    ) {
        SegmentationReport {
            confusionMatrix = deepCopy(confusionMatrix);
            iou = List.copyOf(iou);
            dice = List.copyOf(dice);
        }

        private static long[][] deepCopy(long[][] input) {
            long[][] result = new long[input.length][];

            for (int i = 0; i < input.length; i++) {
                result[i] = input[i].clone();
            }

            return result;
        }
    }

    record ImageMetadata(
        String imageId,
        int width,
        int height
    ) {
        ImageMetadata {
            if (imageId == null || imageId.isBlank()) {
                throw new ValidationException("Invalid image ID.");
            }

            if (width <= 0 || height <= 0) {
                throw new ValidationException(
                    "Invalid image dimensions."
                );
            }
        }
    }

    record AnalysisResult(
        ImageMetadata image,
        List<Detection> detections,
        Evaluation evaluation,
        SegmentationReport segmentation
    ) {
        AnalysisResult {
            detections = List.copyOf(detections);
            Objects.requireNonNull(image);
            Objects.requireNonNull(evaluation);
            Objects.requireNonNull(segmentation);
        }
    }

    // ========================================================
    // 4. VALIDATION UTILITIES
    // ========================================================

    static void validateProbability(double value, String name) {
        if (
            !Double.isFinite(value) ||
            value < 0 ||
            value > 1
        ) {
            throw new ValidationException(
                name + " must be between 0 and 1."
            );
        }
    }

    static double sigmoid(double value) {
        if (value >= 0) {
            return 1 / (1 + Math.exp(-value));
        }

        double z = Math.exp(value);
        return z / (1 + z);
    }

    // ========================================================
    // 5. BOUNDING-BOX GEOMETRY
    // ========================================================

    static double calculateIoU(BoundingBox a, BoundingBox b) {
        double x1 = Math.max(a.x1(), b.x1());
        double y1 = Math.max(a.y1(), b.y1());

        double x2 = Math.min(a.x2(), b.x2());
        double y2 = Math.min(a.y2(), b.y2());

        double intersection =
            Math.max(0, x2 - x1) * Math.max(0, y2 - y1);

        double union = a.area() + b.area() - intersection;

        return union > 0 ? intersection / union : 0;
    }

    static double calculateGIoU(BoundingBox a, BoundingBox b) {
        double intersection = intersectionArea(a, b);
        double union = a.area() + b.area() - intersection;

        double enclosingWidth =
            Math.max(a.x2(), b.x2()) - Math.min(a.x1(), b.x1());

        double enclosingHeight =
            Math.max(a.y2(), b.y2()) - Math.min(a.y1(), b.y1());

        double enclosingArea = enclosingWidth * enclosingHeight;

        if (union <= 0 || enclosingArea <= 0) {
            return 0;
        }

        return 1 - (union - intersection) / enclosingArea;
    }

    static double intersectionArea(BoundingBox a, BoundingBox b) {
        double width = Math.max(
            0,
            Math.min(a.x2(), b.x2()) - Math.max(a.x1(), b.x1())
        );

        double height = Math.max(
            0,
            Math.min(a.y2(), b.y2()) - Math.max(a.y1(), b.y1())
        );

        return width * height;
    }

    // ========================================================
    // 6. YOLO DETECTION SERVICE
    // ========================================================

    static class YOLOService {

        private final double confidenceThreshold;
        private final double nmsThreshold;
        private final int maximumDetections;

        YOLOService(
            double confidenceThreshold,
            double nmsThreshold,
            int maximumDetections
        ) {
            validateProbability(
                confidenceThreshold,
                "confidenceThreshold"
            );

            validateProbability(nmsThreshold, "nmsThreshold");

            if (maximumDetections < 1) {
                throw new ValidationException(
                    "Maximum detections must be positive."
                );
            }

            this.confidenceThreshold = confidenceThreshold;
            this.nmsThreshold = nmsThreshold;
            this.maximumDetections = maximumDetections;
        }

        List<Detection> decode(
            double[] prediction,
            int gridX,
            int gridY,
            int gridSize,
            int imageWidth,
            int imageHeight,
            List<double[]> anchors
        ) {
            if (
                gridSize <= 0 ||
                imageWidth <= 0 ||
                imageHeight <= 0 ||
                anchors.isEmpty()
            ) {
                throw new ValidationException(
                    "Invalid YOLO input dimensions."
                );
            }

            int expected = anchors.size() * 5;

            if (prediction.length <= expected) {
                throw new ValidationException(
                    "Incomplete YOLO prediction."
                );
            }

            for (double value : prediction) {
                if (!Double.isFinite(value)) {
                    throw new ValidationException(
                        "Non-finite YOLO prediction."
                    );
                }
            }

            List<Detection> results = new ArrayList<>();

            for (int i = 0; i < anchors.size(); i++) {
                double[] anchor = anchors.get(i);

                if (
                    anchor.length != 2 ||
                    anchor[0] <= 0 ||
                    anchor[1] <= 0
                ) {
                    throw new ValidationException(
                        "Invalid anchor dimensions."
                    );
                }

                int offset = i * 5;

                double tx = prediction[offset];
                double ty = prediction[offset + 1];
                double tw = prediction[offset + 2];
                double th = prediction[offset + 3];

                double objectness = sigmoid(prediction[offset + 4]);

                int classId = 0;
                double bestProbability = -1;

                for (int c = expected; c < prediction.length; c++) {
                    double probability = sigmoid(prediction[c]);

                    if (probability > bestProbability) {
                        bestProbability = probability;
                        classId = c - expected;
                    }
                }

                double confidence = objectness * bestProbability;

                if (confidence < confidenceThreshold) {
                    continue;
                }

                double cx =
                    (gridX + sigmoid(tx)) / gridSize * imageWidth;

                double cy =
                    (gridY + sigmoid(ty)) / gridSize * imageHeight;

                double width =
                    Math.exp(Math.max(-10, Math.min(10, tw)))
                    * anchor[0];

                double height =
                    Math.exp(Math.max(-10, Math.min(10, th)))
                    * anchor[1];

                BoundingBox predicted = new BoundingBox(
                    cx - width / 2,
                    cy - height / 2,
                    cx + width / 2,
                    cy + height / 2
                );

                BoundingBox clipped = predicted.clip(
                    imageWidth,
                    imageHeight
                );

                if (clipped != null) {
                    results.add(new Detection(
                        clipped,
                        classId,
                        confidence,
                        ModelType.YOLO,
                        objectness
                    ));
                }
            }

            return results;
        }

        List<Detection> process(List<Detection> raw) {
            List<Detection> filtered = raw.stream()
                .filter(d -> d.model() == ModelType.YOLO)
                .filter(d -> d.confidence() >= confidenceThreshold)
                .collect(Collectors.toCollection(ArrayList::new));

            return NonMaximumSuppression.apply(
                filtered,
                nmsThreshold,
                maximumDetections,
                false
            );
        }
    }

    // ========================================================
    // 7. NON-MAXIMUM SUPPRESSION SERVICE
    // ========================================================

    static class NonMaximumSuppression {

        static List<Detection> apply(
            List<Detection> detections,
            double threshold,
            int maximum,
            boolean classAgnostic
        ) {
            validateProbability(threshold, "NMS threshold");

            if (maximum < 1) {
                throw new ValidationException(
                    "Maximum detections must be positive."
                );
            }

            Map<Integer, List<Detection>> groups =
                new LinkedHashMap<>();

            for (Detection detection : detections) {
                int key = classAgnostic ? -1 : detection.classId();

                groups.computeIfAbsent(
                    key,
                    ignored -> new ArrayList<>()
                ).add(detection);
            }

            List<Detection> result = new ArrayList<>();

            for (List<Detection> group : groups.values()) {
                group.sort(
                    Comparator.comparingDouble(
                        Detection::confidence
                    ).reversed()
                );

                while (!group.isEmpty() && result.size() < maximum) {
                    Detection best = group.remove(0);
                    result.add(best);

                    group.removeIf(
                        candidate ->
                            calculateIoU(
                                best.box(),
                                candidate.box()
                            ) > threshold
                    );
                }

                if (result.size() >= maximum) {
                    break;
                }
            }

            result.sort(
                Comparator.comparingDouble(
                    Detection::confidence
                ).reversed()
            );

            return List.copyOf(result);
        }
    }

    // ========================================================
    // 8. FASTER R-CNN ANCHOR SERVICE
    // ========================================================

    static class AnchorGenerator {

        List<Anchor> generate(
            int featureWidth,
            int featureHeight,
            int stride,
            List<Double> scales,
            List<Double> aspectRatios
        ) {
            if (
                featureWidth <= 0 ||
                featureHeight <= 0 ||
                stride <= 0 ||
                scales.isEmpty() ||
                aspectRatios.isEmpty()
            ) {
                throw new ValidationException(
                    "Invalid anchor configuration."
                );
            }

            List<Anchor> anchors = new ArrayList<>();

            for (int y = 0; y < featureHeight; y++) {
                for (int x = 0; x < featureWidth; x++) {
                    double cx = (x + 0.5) * stride;
                    double cy = (y + 0.5) * stride;

                    for (double scale : scales) {
                        for (double ratio : aspectRatios) {
                            if (scale <= 0 || ratio <= 0) {
                                throw new ValidationException(
                                    "Anchor scales and ratios must be positive."
                                );
                            }

                            double width = scale / Math.sqrt(ratio);
                            double height = scale * Math.sqrt(ratio);

                            anchors.add(new Anchor(
                                new BoundingBox(
                                    cx - width / 2,
                                    cy - height / 2,
                                    cx + width / 2,
                                    cy + height / 2
                                ),
                                anchors.size(),
                                x,
                                y
                            ));
                        }
                    }
                }
            }

            return List.copyOf(anchors);
        }
    }

    // ========================================================
    // 9. BOUNDING-BOX REGRESSION
    // ========================================================

    static class BoundingBoxRegressor {

        static BoundingBox decode(
            BoundingBox anchor,
            double[] delta
        ) {
            if (delta.length != 4) {
                throw new ValidationException(
                    "Four regression values are required."
                );
            }

            for (double value : delta) {
                if (!Double.isFinite(value)) {
                    throw new ValidationException(
                        "Non-finite regression offset."
                    );
                }
            }

            double cx = anchor.centerX();
            double cy = anchor.centerY();

            double predictedCx = cx + delta[0] * anchor.width();
            double predictedCy = cy + delta[1] * anchor.height();

            double width = anchor.width() *
                Math.exp(Math.max(-10, Math.min(10, delta[2])));

            double height = anchor.height() *
                Math.exp(Math.max(-10, Math.min(10, delta[3])));

            return new BoundingBox(
                predictedCx - width / 2,
                predictedCy - height / 2,
                predictedCx + width / 2,
                predictedCy + height / 2
            );
        }
    }

    // ========================================================
    // 10. REGION PROPOSAL NETWORK
    // ========================================================

    static class RegionProposalService {

        private final int preNmsLimit;
        private final int postNmsLimit;
        private final double threshold;

        RegionProposalService(
            int preNmsLimit,
            int postNmsLimit,
            double threshold
        ) {
            if (preNmsLimit < 1 || postNmsLimit < 1) {
                throw new ValidationException(
                    "Proposal limits must be positive."
                );
            }

            validateProbability(threshold, "RPN threshold");

            this.preNmsLimit = preNmsLimit;
            this.postNmsLimit = postNmsLimit;
            this.threshold = threshold;
        }

        List<Proposal> generate(
            List<Anchor> anchors,
            double[] objectness,
            double[][] regressions,
            int imageWidth,
            int imageHeight
        ) {
            if (
                anchors.size() != objectness.length ||
                anchors.size() != regressions.length
            ) {
                throw new ValidationException(
                    "RPN inputs have inconsistent lengths."
                );
            }

            List<Proposal> candidates = new ArrayList<>();

            for (int i = 0; i < anchors.size(); i++) {
                validateProbability(
                    objectness[i],
                    "RPN objectness"
                );

                BoundingBox predicted =
                    BoundingBoxRegressor.decode(
                        anchors.get(i).box(),
                        regressions[i]
                    );

                BoundingBox clipped = predicted.clip(
                    imageWidth,
                    imageHeight
                );

                if (clipped != null && objectness[i] > 0) {
                    candidates.add(new Proposal(
                        clipped,
                        objectness[i],
                        anchors.get(i).id()
                    ));
                }
            }

            candidates.sort(
                Comparator.comparingDouble(
                    Proposal::score
                ).reversed()
            );

            if (candidates.size() > preNmsLimit) {
                candidates = new ArrayList<>(
                    candidates.subList(0, preNmsLimit)
                );
            }

            List<Detection> detections = candidates.stream()
                .map(p -> new Detection(
                    p.box(),
                    0,
                    p.score(),
                    ModelType.FASTER_RCNN,
                    p.score()
                ))
                .collect(Collectors.toCollection(ArrayList::new));

            List<Detection> selected =
                NonMaximumSuppression.apply(
                    detections,
                    threshold,
                    postNmsLimit,
                    true
                );

            Set<String> keys = selected.stream()
                .map(d -> boxKey(d.box()))
                .collect(Collectors.toSet());

            return candidates.stream()
                .filter(p -> keys.contains(boxKey(p.box())))
                .toList();
        }

        private static String boxKey(BoundingBox box) {
            return box.x1() + ":" +
                box.y1() + ":" +
                box.x2() + ":" +
                box.y2();
        }
    }

    // ========================================================
    // 11. SEMANTIC SEGMENTATION SERVICE
    // ========================================================

    static class SegmentationService {

        SegmentationReport evaluate(
            int[][] groundTruth,
            int[][] prediction,
            int classCount
        ) {
            if (
                groundTruth.length == 0 ||
                groundTruth.length != prediction.length ||
                classCount < 2
            ) {
                throw new ValidationException(
                    "Invalid segmentation inputs."
                );
            }

            int width = groundTruth[0].length;

            if (width == 0) {
                throw new ValidationException(
                    "Segmentation rows cannot be empty."
                );
            }

            long[][] matrix = new long[classCount][classCount];

            for (int y = 0; y < groundTruth.length; y++) {
                if (
                    groundTruth[y].length != width ||
                    prediction[y].length != width
                ) {
                    throw new ValidationException(
                        "Masks must be rectangular."
                    );
                }

                for (int x = 0; x < width; x++) {
                    int gt = groundTruth[y][x];
                    int pred = prediction[y][x];

                    if (
                        gt < 0 || gt >= classCount ||
                        pred < 0 || pred >= classCount
                    ) {
                        throw new ValidationException(
                            "Invalid segmentation class."
                        );
                    }

                    matrix[gt][pred]++;
                }
            }

            List<Double> iouValues = new ArrayList<>();
            List<Double> diceValues = new ArrayList<>();

            double iouSum = 0;
            int presentClasses = 0;

            for (int c = 0; c < classCount; c++) {
                long tp = matrix[c][c];
                long fp = 0;
                long fn = 0;
                long support = 0;

                for (int i = 0; i < classCount; i++) {
                    fp += matrix[i][c];
                    fn += matrix[c][i];
                    support += matrix[c][i];
                }

                fp -= tp;
                fn -= tp;

                double union = tp + fp + fn;
                double diceDenominator = 2.0 * tp + fp + fn;

                double iou = union > 0 ? tp / union : 0;
                double dice = diceDenominator > 0
                    ? 2.0 * tp / diceDenominator
                    : 0;

                iouValues.add(iou);
                diceValues.add(dice);

                if (support > 0) {
                    iouSum += iou;
                    presentClasses++;
                }
            }

            double meanIoU = presentClasses > 0
                ? iouSum / presentClasses
                : 0;

            return new SegmentationReport(
                matrix,
                iouValues,
                diceValues,
                meanIoU
            );
        }
    }

    // ========================================================
    // 12. INSTANCE SEGMENTATION
    // ========================================================

    static class InstanceSegmentationService {

        List<List<int[]>> connectedComponents(int[][] mask) {
            if (mask.length == 0 || mask[0].length == 0) {
                throw new ValidationException("Empty binary mask.");
            }

            int height = mask.length;
            int width = mask[0].length;

            for (int[] row : mask) {
                if (row.length != width) {
                    throw new ValidationException(
                        "Binary mask must be rectangular."
                    );
                }

                for (int value : row) {
                    if (value != 0 && value != 1) {
                        throw new ValidationException(
                            "Binary mask accepts 0 and 1."
                        );
                    }
                }
            }

            boolean[][] visited = new boolean[height][width];

            List<List<int[]>> components = new ArrayList<>();

            int[] dy = {-1, 1, 0, 0};
            int[] dx = {0, 0, -1, 1};

            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    if (mask[y][x] == 0 || visited[y][x]) {
                        continue;
                    }

                    List<int[]> component = new ArrayList<>();
                    List<int[]> stack = new ArrayList<>();

                    stack.add(new int[]{y, x});
                    visited[y][x] = true;

                    while (!stack.isEmpty()) {
                        int[] current = stack.remove(
                            stack.size() - 1
                        );

                        int cy = current[0];
                        int cx = current[1];

                        component.add(current);

                        for (int d = 0; d < 4; d++) {
                            int ny = cy + dy[d];
                            int nx = cx + dx[d];

                            if (
                                ny >= 0 && ny < height &&
                                nx >= 0 && nx < width &&
                                mask[ny][nx] == 1 &&
                                !visited[ny][nx]
                            ) {
                                visited[ny][nx] = true;
                                stack.add(new int[]{ny, nx});
                            }
                        }
                    }

                    components.add(List.copyOf(component));
                }
            }

            return List.copyOf(components);
        }
    }

    // ========================================================
    // 13. DETECTION EVALUATION SERVICE
    // ========================================================

    static class DetectionEvaluationService {

        Evaluation evaluate(
            List<Detection> predictions,
            List<Detection> groundTruth,
            double iouThreshold
        ) {
            validateProbability(iouThreshold, "IoU threshold");

            List<Detection> ordered = predictions.stream()
                .sorted(
                    Comparator.comparingDouble(
                        Detection::confidence
                    ).reversed()
                )
                .toList();

            Set<Integer> matched = new HashSet<>();

            int tp = 0;
            int fp = 0;

            for (Detection prediction : ordered) {
                double bestIoU = 0;
                int bestIndex = -1;

                for (int i = 0; i < groundTruth.size(); i++) {
                    Detection target = groundTruth.get(i);

                    if (
                        matched.contains(i) ||
                        target.classId() != prediction.classId()
                    ) {
                        continue;
                    }

                    double iou = calculateIoU(
                        prediction.box(),
                        target.box()
                    );

                    if (iou > bestIoU) {
                        bestIoU = iou;
                        bestIndex = i;
                    }
                }

                if (
                    bestIndex >= 0 &&
                    bestIoU >= iouThreshold
                ) {
                    tp++;
                    matched.add(bestIndex);
                } else {
                    fp++;
                }
            }

            int fn = groundTruth.size() - tp;

            double precision = tp + fp > 0
                ? (double) tp / (tp + fp)
                : 0;

            double recall = tp + fn > 0
                ? (double) tp / (tp + fn)
                : 0;

            double f1 = precision + recall > 0
                ? 2 * precision * recall / (precision + recall)
                : 0;

            return new Evaluation(
                tp,
                fp,
                fn,
                precision,
                recall,
                f1
            );
        }
    }

    // ========================================================
    // 14. MODEL POLICY
    // ========================================================

    record ModelPolicy(
        double confidenceThreshold,
        double nmsThreshold,
        int maximumDetections,
        boolean requireFiniteCoordinates
    ) {
        ModelPolicy {
            validateProbability(
                confidenceThreshold,
                "confidenceThreshold"
            );

            validateProbability(nmsThreshold, "nmsThreshold");

            if (maximumDetections < 1) {
                throw new ValidationException(
                    "Invalid maximum detections."
                );
            }
        }
    }

    // ========================================================
    // 15. PIPELINE STATE MANAGEMENT
    // ========================================================

    static class PipelineStateMachine {

        private PipelineState state = PipelineState.CREATED;

        private final Map<PipelineState, Set<PipelineState>> transitions =
            Map.of(
                PipelineState.CREATED,
                Set.of(PipelineState.VALIDATING),

                PipelineState.VALIDATING,
                Set.of(
                    PipelineState.DETECTING,
                    PipelineState.FAILED
                ),

                PipelineState.DETECTING,
                Set.of(
                    PipelineState.SEGMENTING,
                    PipelineState.FAILED
                ),

                PipelineState.SEGMENTING,
                Set.of(
                    PipelineState.EVALUATING,
                    PipelineState.FAILED
                ),

                PipelineState.EVALUATING,
                Set.of(
                    PipelineState.COMPLETED,
                    PipelineState.FAILED
                ),

                PipelineState.COMPLETED,
                Set.of(),

                PipelineState.FAILED,
                Set.of()
            );

        void transition(PipelineState next) {
            if (!transitions.get(state).contains(next)) {
                throw new PipelineException(
                    "Invalid transition: " + state + " -> " + next
                );
            }

            state = next;
        }

        PipelineState getState() {
            return state;
        }
    }

    // ========================================================
    // 16. ENTERPRISE COMPUTER VISION SERVICE
    // ========================================================

    static class ComputerVisionApplicationService {

        private final ModelPolicy policy;
        private final YOLOService yoloService;
        private final SegmentationService segmentationService;
        private final DetectionEvaluationService evaluationService;

        ComputerVisionApplicationService(ModelPolicy policy) {
            this.policy = Objects.requireNonNull(policy);

            this.yoloService = new YOLOService(
                policy.confidenceThreshold(),
                policy.nmsThreshold(),
                policy.maximumDetections()
            );

            this.segmentationService = new SegmentationService();

            this.evaluationService =
                new DetectionEvaluationService();
        }

        AnalysisResult execute(
            ImageMetadata metadata,
            List<Detection> rawDetections,
            List<Detection> groundTruth,
            int[][] groundTruthMask,
            int[][] predictedMask,
            int classCount
        ) {
            PipelineStateMachine state = new PipelineStateMachine();

            try {
                state.transition(PipelineState.VALIDATING);

                Objects.requireNonNull(metadata);
                Objects.requireNonNull(rawDetections);
                Objects.requireNonNull(groundTruth);

                state.transition(PipelineState.DETECTING);

                List<Detection> clipped = rawDetections.stream()
                    .filter(d -> d.model() == ModelType.YOLO)
                    .filter(
                        d -> d.confidence() >=
                            policy.confidenceThreshold()
                    )
                    .map(d -> {
                        BoundingBox box = d.box().clip(
                            metadata.width(),
                            metadata.height()
                        );

                        if (box == null) {
                            return null;
                        }

                        return new Detection(
                            box,
                            d.classId(),
                            d.confidence(),
                            d.model(),
                            d.objectness()
                        );
                    })
                    .filter(Objects::nonNull)
                    .collect(Collectors.toCollection(ArrayList::new));

                List<Detection> finalDetections =
                    yoloService.process(clipped);

                state.transition(PipelineState.SEGMENTING);

                SegmentationReport segmentation =
                    segmentationService.evaluate(
                        groundTruthMask,
                        predictedMask,
                        classCount
                    );

                state.transition(PipelineState.EVALUATING);

                Evaluation evaluation =
                    evaluationService.evaluate(
                        finalDetections,
                        groundTruth,
                        0.5
                    );

                state.transition(PipelineState.COMPLETED);

                return new AnalysisResult(
                    metadata,
                    finalDetections,
                    evaluation,
                    segmentation
                );
            } catch (RuntimeException exception) {
                if (
                    state.getState() != PipelineState.COMPLETED &&
                    state.getState() != PipelineState.FAILED
                ) {
                    state.transition(PipelineState.FAILED);
                }

                throw new PipelineException(
                    "Enterprise computer vision execution failed: " +
                    exception.getMessage()
                );
            }
        }
    }

    // ========================================================
    // 17. EXECUTABLE ENTERPRISE SCENARIO
    // ========================================================

    public static void main(String[] args) {

        try {
            System.out.println(
                "ADVANCED COMPUTER VISION ENTERPRISE ENGINE"
            );

            System.out.println(
                "=========================================="
            );

            ModelPolicy policy = new ModelPolicy(
                0.25,
                0.45,
                100,
                true
            );

            List<Detection> detections = List.of(
                new Detection(
                    new BoundingBox(20, 20, 150, 150),
                    0,
                    0.96,
                    ModelType.YOLO,
                    1.0
                ),
                new Detection(
                    new BoundingBox(25, 25, 148, 148),
                    0,
                    0.78,
                    ModelType.YOLO,
                    1.0
                ),
                new Detection(
                    new BoundingBox(200, 50, 300, 180),
                    1,
                    0.91,
                    ModelType.YOLO,
                    1.0
                )
            );

            List<Detection> groundTruth = List.of(
                new Detection(
                    new BoundingBox(20, 20, 150, 150),
                    0,
                    1.0,
                    ModelType.YOLO,
                    1.0
                ),
                new Detection(
                    new BoundingBox(200, 50, 300, 180),
                    1,
                    1.0,
                    ModelType.YOLO,
                    1.0
                )
            );

            int[][] gtMask = {
                {0, 0, 1, 1},
                {0, 1, 1, 1},
                {2, 2, 2, 0},
                {2, 2, 0, 0}
            };

            int[][] predMask = {
                {0, 0, 1, 1},
                {0, 1, 1, 0},
                {2, 2, 2, 0},
                {2, 0, 0, 0}
            };

            ComputerVisionApplicationService application =
                new ComputerVisionApplicationService(policy);

            AnalysisResult result = application.execute(
                new ImageMetadata(
                    "traffic-camera-001",
                    640,
                    480
                ),
                detections,
                groundTruth,
                gtMask,
                predMask,
                3
            );

            System.out.println("\nYOLO DETECTIONS");

            for (Detection detection : result.detections()) {
                System.out.printf(
                    "Class=%d Confidence=%.3f Box=%s%n",
                    detection.classId(),
                    detection.confidence(),
                    detection.box()
                );
            }

            System.out.println("\nDETECTION EVALUATION");

            System.out.println(result.evaluation());

            // Faster R-CNN anchor and proposal workflow.
            AnchorGenerator anchorGenerator = new AnchorGenerator();

            List<Anchor> anchors = anchorGenerator.generate(
                4,
                4,
                16,
                List.of(32.0, 64.0),
                List.of(0.5, 1.0, 2.0)
            );

            double[] scores = new double[anchors.size()];
            double[][] regressions = new double[anchors.size()][4];

            for (int i = 0; i < anchors.size(); i++) {
                scores[i] = i % 7 == 0 ? 0.95 : 0.10;
                regressions[i] = new double[]{0, 0, 0, 0};
            }

            RegionProposalService proposalService =
                new RegionProposalService(600, 100, 0.7);

            List<Proposal> proposals = proposalService.generate(
                anchors,
                scores,
                regressions,
                640,
                480
            );

            System.out.println("\nFASTER R-CNN");
            System.out.println("Generated anchors: " + anchors.size());
            System.out.println("Selected proposals: " + proposals.size());

            // YOLO decoder.
            List<Detection> decoded = new YOLOService(
                0.25,
                0.45,
                100
            ).decode(
                new double[]{0, 0, 0, 0, 4, 4, -2},
                2,
                2,
                13,
                416,
                416,
                List.of(new double[]{40, 60})
            );

            System.out.println(
                "Decoded YOLO predictions: " + decoded.size()
            );

            // Semantic segmentation.
            System.out.println("\nSEMANTIC SEGMENTATION");

            System.out.println(
                "Mean IoU: " +
                result.segmentation().meanIoU()
            );

            System.out.println(
                "Per-class IoU: " +
                result.segmentation().iou()
            );

            // Instance segmentation.
            int[][] binaryMask = {
                {0, 1, 1, 0, 0},
                {0, 1, 1, 0, 1},
                {0, 0, 0, 0, 1},
                {1, 1, 0, 0, 0}
            };

            InstanceSegmentationService instanceService =
                new InstanceSegmentationService();

            List<List<int[]>> instances =
                instanceService.connectedComponents(binaryMask);

            System.out.println("\nINSTANCE SEGMENTATION");
            System.out.println(
                "Detected instances: " + instances.size()
            );

            if (
                result.detections().size() != 2 ||
                result.evaluation().truePositives() != 2 ||
                instances.size() != 3 ||
                proposals.isEmpty() ||
                decoded.size() != 1
            ) {
                throw new VisionException(
                    "Enterprise validation failed."
                );
            }

            System.out.println(
                "\nAll enterprise validation checks passed."
            );

        } catch (VisionException exception) {
            System.err.println(
                "VISION ERROR: " + exception.getMessage()
            );

            System.exitCodePlaceholder();
        } catch (RuntimeException exception) {
            System.err.println(
                "UNEXPECTED ERROR: " + exception.getMessage()
            );

            throw exception;
        }
    }

    private static final class SystemExit {
        private SystemExit() {}
    }
}
