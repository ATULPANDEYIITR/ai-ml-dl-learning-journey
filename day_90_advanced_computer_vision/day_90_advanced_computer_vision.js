'use strict';

/*
 * Advanced Computer Vision: Event-driven detection and segmentation.
 *
 * Implements:
 * - YOLO prediction decoding
 * - Class-aware and class-agnostic NMS
 * - Faster R-CNN anchor and proposal processing
 * - Detection evaluation
 * - Semantic segmentation metrics
 * - Instance segmentation connected components
 * - Asynchronous inference orchestration
 * - Model configuration validation
 * - Event-driven audit logging
 *
 * Runtime: Node.js 18+
 * Dependencies: None
 */

const { EventEmitter } = require('node:events');
const fs = require('node:fs/promises');
const path = require('node:path');

// ============================================================
// 1. DOMAIN MODEL
// ============================================================

const ModelType = Object.freeze({
    YOLO: 'YOLO',
    FASTER_RCNN: 'FASTER_RCNN'
});

const PipelineState = Object.freeze({
    CREATED: 'CREATED',
    VALIDATING: 'VALIDATING',
    DETECTING: 'DETECTING',
    SEGMENTING: 'SEGMENTING',
    EVALUATING: 'EVALUATING',
    COMPLETED: 'COMPLETED',
    FAILED: 'FAILED'
});

class ValidationError extends Error {
    constructor(message) {
        super(message);
        this.name = 'ValidationError';
    }
}

class InferenceError extends Error {
    constructor(message, cause) {
        super(message, { cause });
        this.name = 'InferenceError';
    }
}

function assertFinite(value, name) {
    if (!Number.isFinite(value)) {
        throw new ValidationError(`${name} must be finite.`);
    }
}

function validateProbability(value, name) {
    assertFinite(value, name);

    if (value < 0 || value > 1) {
        throw new ValidationError(`${name} must be between 0 and 1.`);
    }
}

class BoundingBox {
    constructor(x1, y1, x2, y2) {
        [x1, y1, x2, y2].forEach((v, i) =>
            assertFinite(v, `coordinate_${i}`)
        );

        if (x2 <= x1 || y2 <= y1) {
            throw new ValidationError(
                'Bounding box must have positive dimensions.'
            );
        }

        this.x1 = x1;
        this.y1 = y1;
        this.x2 = x2;
        this.y2 = y2;

        Object.freeze(this);
    }

    get area() {
        return (this.x2 - this.x1) * (this.y2 - this.y1);
    }

    get width() {
        return this.x2 - this.x1;
    }

    get height() {
        return this.y2 - this.y1;
    }

    clip(width, height) {
        const x1 = Math.max(0, Math.min(width, this.x1));
        const y1 = Math.max(0, Math.min(height, this.y1));
        const x2 = Math.max(0, Math.min(width, this.x2));
        const y2 = Math.max(0, Math.min(height, this.y2));

        if (x2 <= x1 || y2 <= y1) {
            return null;
        }

        return new BoundingBox(x1, y1, x2, y2);
    }
}

class Detection {
    constructor({
        box,
        classId,
        confidence,
        model,
        objectness = 1
    }) {
        if (!(box instanceof BoundingBox)) {
            throw new ValidationError('Invalid bounding box.');
        }

        if (!Number.isInteger(classId) || classId < 0) {
            throw new ValidationError('Invalid class ID.');
        }

        validateProbability(confidence, 'confidence');
        validateProbability(objectness, 'objectness');

        if (!Object.values(ModelType).includes(model)) {
            throw new ValidationError('Unsupported model type.');
        }

        this.box = box;
        this.classId = classId;
        this.confidence = confidence;
        this.model = model;
        this.objectness = objectness;

        Object.freeze(this);
    }
}

// ============================================================
// 2. GEOMETRY
// ============================================================

function calculateIoU(a, b) {
    const x1 = Math.max(a.x1, b.x1);
    const y1 = Math.max(a.y1, b.y1);
    const x2 = Math.min(a.x2, b.x2);
    const y2 = Math.min(a.y2, b.y2);

    const intersection =
        Math.max(0, x2 - x1) * Math.max(0, y2 - y1);

    const union = a.area + b.area - intersection;

    return union > 0 ? intersection / union : 0;
}

function sigmoid(x) {
    if (x >= 0) {
        return 1 / (1 + Math.exp(-x));
    }

    const z = Math.exp(x);
    return z / (1 + z);
}

function softmax(values) {
    if (!Array.isArray(values) || values.length === 0) {
        throw new ValidationError('Softmax requires non-empty values.');
    }

    values.forEach((v) => assertFinite(v, 'logit'));

    const maximum = Math.max(...values);
    const exponents = values.map(v => Math.exp(v - maximum));
    const denominator = exponents.reduce((a, b) => a + b, 0);

    return exponents.map(v => v / denominator);
}

// ============================================================
// 3. NON-MAXIMUM SUPPRESSION
// ============================================================

function nms(detections, {
    iouThreshold = 0.45,
    maxDetections = 100,
    classAgnostic = false
} = {}) {
    validateProbability(iouThreshold, 'iouThreshold');

    if (!Number.isInteger(maxDetections) || maxDetections < 1) {
        throw new ValidationError('Invalid maximum detections.');
    }

    const groups = new Map();

    for (const detection of detections) {
        const key = classAgnostic ? -1 : detection.classId;

        if (!groups.has(key)) {
            groups.set(key, []);
        }

        groups.get(key).push(detection);
    }

    const selected = [];

    for (const candidates of groups.values()) {
        candidates.sort((a, b) => b.confidence - a.confidence);

        while (candidates.length && selected.length < maxDetections) {
            const best = candidates.shift();
            selected.push(best);

            const survivors = [];

            for (const candidate of candidates) {
                if (
                    calculateIoU(best.box, candidate.box)
                    <= iouThreshold
                ) {
                    survivors.push(candidate);
                }
            }

            candidates.splice(0, candidates.length, ...survivors);
        }

        if (selected.length >= maxDetections) {
            break;
        }
    }

    return selected.sort(
        (a, b) => b.confidence - a.confidence
    );
}

// ============================================================
// 4. YOLO DECODING
// ============================================================

function decodeYOLO({
    predictions,
    gridX,
    gridY,
    gridSize,
    imageWidth,
    imageHeight,
    anchors,
    confidenceThreshold = 0.25
}) {
    validateProbability(confidenceThreshold, 'confidenceThreshold');

    if (
        !Number.isInteger(gridSize) ||
        gridSize <= 0 ||
        imageWidth <= 0 ||
        imageHeight <= 0
    ) {
        throw new ValidationError('Invalid image or grid dimensions.');
    }

    if (!Array.isArray(anchors) || anchors.length === 0) {
        throw new ValidationError('YOLO requires anchors.');
    }

    const expected = anchors.length * 5;

    if (predictions.length < expected + 1) {
        throw new ValidationError('Incomplete YOLO predictions.');
    }

    const detections = [];

    anchors.forEach((anchor, index) => {
        const [anchorWidth, anchorHeight] = anchor;

        if (anchorWidth <= 0 || anchorHeight <= 0) {
            throw new ValidationError('Invalid anchor dimensions.');
        }

        const offset = index * 5;

        const tx = predictions[offset];
        const ty = predictions[offset + 1];
        const tw = predictions[offset + 2];
        const th = predictions[offset + 3];
        const objectness = sigmoid(predictions[offset + 4]);

        const classLogits = predictions.slice(expected);
        const classProbabilities = classLogits.map(sigmoid);

        const classId = classProbabilities.indexOf(
            Math.max(...classProbabilities)
        );

        const confidence = objectness * classProbabilities[classId];

        if (confidence < confidenceThreshold) {
            return;
        }

        const centerX =
            (gridX + sigmoid(tx)) / gridSize * imageWidth;

        const centerY =
            (gridY + sigmoid(ty)) / gridSize * imageHeight;

        const width =
            Math.exp(Math.max(-10, Math.min(10, tw))) * anchorWidth;

        const height =
            Math.exp(Math.max(-10, Math.min(10, th))) * anchorHeight;

        const box = new BoundingBox(
            centerX - width / 2,
            centerY - height / 2,
            centerX + width / 2,
            centerY + height / 2
        ).clip(imageWidth, imageHeight);

        if (box) {
            detections.push(
                new Detection({
                    box,
                    classId,
                    confidence,
                    objectness,
                    model: ModelType.YOLO
                })
            );
        }
    });

    return detections;
}

// ============================================================
// 5. FASTER R-CNN REGION PROPOSAL NETWORK
// ============================================================

function generateAnchors({
    featureWidth,
    featureHeight,
    stride,
    scales,
    ratios
}) {
    if (
        featureWidth < 1 ||
        featureHeight < 1 ||
        stride <= 0
    ) {
        throw new ValidationError('Invalid feature-map dimensions.');
    }

    const anchors = [];

    for (let y = 0; y < featureHeight; y++) {
        for (let x = 0; x < featureWidth; x++) {
            const cx = (x + 0.5) * stride;
            const cy = (y + 0.5) * stride;

            for (const scale of scales) {
                for (const ratio of ratios) {
                    if (scale <= 0 || ratio <= 0) {
                        throw new ValidationError('Invalid anchor settings.');
                    }

                    const width = scale / Math.sqrt(ratio);
                    const height = scale * Math.sqrt(ratio);

                    anchors.push({
                        id: anchors.length,
                        box: new BoundingBox(
                            cx - width / 2,
                            cy - height / 2,
                            cx + width / 2,
                            cy + height / 2
                        )
                    });
                }
            }
        }
    }

    return anchors;
}

function decodeRegression(anchor, delta) {
    if (delta.length !== 4) {
        throw new ValidationError('Four regression offsets required.');
    }

    delta.forEach((v) => assertFinite(v, 'regression offset'));

    const cx = (anchor.x1 + anchor.x2) / 2;
    const cy = (anchor.y1 + anchor.y2) / 2;

    const width = anchor.width;
    const height = anchor.height;

    const predictedCx = cx + delta[0] * width;
    const predictedCy = cy + delta[1] * height;

    const predictedWidth =
        width * Math.exp(Math.max(-10, Math.min(10, delta[2])));

    const predictedHeight =
        height * Math.exp(Math.max(-10, Math.min(10, delta[3])));

    return new BoundingBox(
        predictedCx - predictedWidth / 2,
        predictedCy - predictedHeight / 2,
        predictedCx + predictedWidth / 2,
        predictedCy + predictedHeight / 2
    );
}

class FasterRCNNProposalEngine {
    constructor({
        preNmsLimit = 600,
        postNmsLimit = 100,
        nmsThreshold = 0.7
    } = {}) {
        this.preNmsLimit = preNmsLimit;
        this.postNmsLimit = postNmsLimit;
        this.nmsThreshold = nmsThreshold;
    }

    execute(anchors, objectness, regressions, imageWidth, imageHeight) {
        if (
            anchors.length !== objectness.length ||
            anchors.length !== regressions.length
        ) {
            throw new ValidationError('RPN input lengths differ.');
        }

        const proposals = [];

        anchors.forEach((anchor, index) => {
            validateProbability(objectness[index], 'objectness');

            if (objectness[index] === 0) {
                return;
            }

            const predicted = decodeRegression(
                anchor.box,
                regressions[index]
            );

            const clipped = predicted.clip(imageWidth, imageHeight);

            if (clipped) {
                proposals.push({
                    anchorId: anchor.id,
                    box: clipped,
                    score: objectness[index]
                });
            }
        });

        proposals.sort((a, b) => b.score - a.score);

        const candidates = proposals.slice(0, this.preNmsLimit);

        const selected = nms(
            candidates.map(item => new Detection({
                box: item.box,
                classId: 0,
                confidence: item.score,
                model: ModelType.FASTER_RCNN
            })),
            {
                iouThreshold: this.nmsThreshold,
                maxDetections: this.postNmsLimit,
                classAgnostic: true
            }
        );

        const byBox = new Map(
            candidates.map(item => [
                `${item.box.x1},${item.box.y1},${item.box.x2},${item.box.y2}`,
                item.anchorId
            ])
        );

        return selected.map(item => ({
            box: item.box,
            score: item.confidence,
            anchorId: byBox.get(
                `${item.box.x1},${item.box.y1},${item.box.x2},${item.box.y2}`
            )
        }));
    }
}

// ============================================================
// 6. SEGMENTATION
// ============================================================

function validateMaskPair(groundTruth, prediction) {
    if (
        !Array.isArray(groundTruth) ||
        !Array.isArray(prediction) ||
        groundTruth.length === 0 ||
        groundTruth.length !== prediction.length
    ) {
        throw new ValidationError('Invalid segmentation masks.');
    }

    const width = groundTruth[0].length;

    if (width === 0) {
        throw new ValidationError('Masks cannot have empty rows.');
    }

    for (let i = 0; i < groundTruth.length; i++) {
        if (
            groundTruth[i].length !== width ||
            prediction[i].length !== width
        ) {
            throw new ValidationError('Masks must be rectangular and equal.');
        }
    }
}

function segmentationMetrics(groundTruth, prediction, classCount) {
    validateMaskPair(groundTruth, prediction);

    if (!Number.isInteger(classCount) || classCount < 2) {
        throw new ValidationError('At least two classes are required.');
    }

    const matrix = Array.from(
        { length: classCount },
        () => Array(classCount).fill(0)
    );

    for (let y = 0; y < groundTruth.length; y++) {
        for (let x = 0; x < groundTruth[y].length; x++) {
            const gt = groundTruth[y][x];
            const pred = prediction[y][x];

            if (
                !Number.isInteger(gt) ||
                !Number.isInteger(pred) ||
                gt < 0 ||
                gt >= classCount ||
                pred < 0 ||
                pred >= classCount
            ) {
                throw new ValidationError('Invalid mask class ID.');
            }

            matrix[gt][pred]++;
        }
    }

    const perClass = [];
    let iouSum = 0;
    let presentCount = 0;

    for (let c = 0; c < classCount; c++) {
        const tp = matrix[c][c];

        const fp = matrix.reduce(
            (sum, row) => sum + row[c],
            0
        ) - tp;

        const fn = matrix[c].reduce(
            (sum, value) => sum + value,
            0
        ) - tp;

        const union = tp + fp + fn;

        const iou = union ? tp / union : 0;
        const dice = 2 * tp + fp + fn
            ? (2 * tp) / (2 * tp + fp + fn)
            : 0;

        const present = matrix[c].reduce(
            (sum, value) => sum + value,
            0
        ) > 0;

        if (present) {
            iouSum += iou;
            presentCount++;
        }

        perClass.push({
            classId: c,
            iou,
            dice,
            precision: tp + fp ? tp / (tp + fp) : 0,
            recall: tp + fn ? tp / (tp + fn) : 0
        });
    }

    return {
        confusionMatrix: matrix,
        perClass,
        meanIoU: presentCount ? iouSum / presentCount : 0
    };
}

// ============================================================
// 7. INSTANCE SEGMENTATION
// ============================================================

function connectedComponents(mask) {
    if (!Array.isArray(mask) || mask.length === 0) {
        throw new ValidationError('Mask cannot be empty.');
    }

    const height = mask.length;
    const width = mask[0].length;

    if (
        width === 0 ||
        mask.some(row => row.length !== width)
    ) {
        throw new ValidationError('Mask must be rectangular.');
    }

    const visited = new Uint8Array(height * width);
    const components = [];

    const index = (y, x) => y * width + x;

    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            if (mask[y][x] !== 0 && mask[y][x] !== 1) {
                throw new ValidationError('Binary mask accepts only 0 and 1.');
            }

            const start = index(y, x);

            if (mask[y][x] === 0 || visited[start]) {
                continue;
            }

            const component = [];
            const stack = [[y, x]];

            visited[start] = 1;

            while (stack.length) {
                const [cy, cx] = stack.pop();
                component.push([cy, cx]);

                const neighbors = [
                    [cy - 1, cx],
                    [cy + 1, cx],
                    [cy, cx - 1],
                    [cy, cx + 1]
                ];

                for (const [ny, nx] of neighbors) {
                    if (
                        ny < 0 || ny >= height ||
                        nx < 0 || nx >= width
                    ) {
                        continue;
                    }

                    const neighborIndex = index(ny, nx);

                    if (
                        mask[ny][nx] === 1 &&
                        !visited[neighborIndex]
                    ) {
                        visited[neighborIndex] = 1;
                        stack.push([ny, nx]);
                    }
                }
            }

            components.push(component);
        }
    }

    return components;
}

// ============================================================
// 8. OBJECT DETECTION EVALUATION
// ============================================================

function evaluateDetections(predictions, groundTruth, threshold = 0.5) {
    validateProbability(threshold, 'threshold');

    const ordered = [...predictions].sort(
        (a, b) => b.confidence - a.confidence
    );

    const matched = new Set();

    let truePositives = 0;
    let falsePositives = 0;

    for (const prediction of ordered) {
        let bestIoU = 0;
        let bestIndex = -1;

        groundTruth.forEach((target, index) => {
            if (
                matched.has(index) ||
                target.classId !== prediction.classId
            ) {
                return;
            }

            const iou = calculateIoU(prediction.box, target.box);

            if (iou > bestIoU) {
                bestIoU = iou;
                bestIndex = index;
            }
        });

        if (bestIndex >= 0 && bestIoU >= threshold) {
            truePositives++;
            matched.add(bestIndex);
        } else {
            falsePositives++;
        }
    }

    const falseNegatives = groundTruth.length - truePositives;

    const precision = truePositives + falsePositives
        ? truePositives / (truePositives + falsePositives)
        : 0;

    const recall = truePositives + falseNegatives
        ? truePositives / (truePositives + falseNegatives)
        : 0;

    const f1 = precision + recall
        ? 2 * precision * recall / (precision + recall)
        : 0;

    return {
        truePositives,
        falsePositives,
        falseNegatives,
        precision,
        recall,
        f1
    };
}

// ============================================================
// 9. ASYNCHRONOUS EVENT-DRIVEN PIPELINE
// ============================================================

class ComputerVisionService extends EventEmitter {
    #state = PipelineState.CREATED;
    #processing = false;

    constructor({
        confidenceThreshold = 0.25,
        nmsThreshold = 0.45
    } = {}) {
        super();

        validateProbability(confidenceThreshold, 'confidenceThreshold');
        validateProbability(nmsThreshold, 'nmsThreshold');

        this.confidenceThreshold = confidenceThreshold;
        this.nmsThreshold = nmsThreshold;
    }

    get state() {
        return this.#state;
    }

    transition(next) {
        const allowed = {
            CREATED: ['VALIDATING'],
            VALIDATING: ['DETECTING', 'FAILED'],
            DETECTING: ['SEGMENTING', 'FAILED'],
            SEGMENTING: ['EVALUATING', 'FAILED'],
            EVALUATING: ['COMPLETED', 'FAILED'],
            COMPLETED: [],
            FAILED: []
        };

        if (!allowed[this.#state].includes(next)) {
            throw new InferenceError(
                `Invalid state transition: ${this.#state} -> ${next}`
            );
        }

        const previous = this.#state;
        this.#state = next;

        this.emit('stateChanged', {
            previous,
            current: next,
            timestamp: new Date().toISOString()
        });
    }

    async analyze({
        imageId,
        width,
        height,
        detections,
        groundTruth,
        groundTruthMask,
        predictedMask
    }) {
        if (this.#processing) {
            throw new InferenceError(
                'This service instance is already processing an image.'
            );
        }

        if (this.#state !== PipelineState.CREATED) {
            throw new InferenceError(
                'Create a new service instance for each analysis.'
            );
        }

        this.#processing = true;

        try {
            this.transition(PipelineState.VALIDATING);

            if (
                typeof imageId !== 'string' ||
                !imageId.trim() ||
                !Number.isInteger(width) ||
                !Number.isInteger(height) ||
                width <= 0 ||
                height <= 0
            ) {
                throw new ValidationError('Invalid image metadata.');
            }

            await Promise.resolve();

            this.transition(PipelineState.DETECTING);

            const clipped = detections
                .filter(item => item.model === ModelType.YOLO)
                .filter(item => item.confidence >= this.confidenceThreshold)
                .map(item => {
                    const box = item.box.clip(width, height);

                    if (!box) {
                        return null;
                    }

                    return new Detection({
                        box,
                        classId: item.classId,
                        confidence: item.confidence,
                        model: item.model,
                        objectness: item.objectness
                    });
                })
                .filter(Boolean);

            const finalDetections = nms(clipped, {
                iouThreshold: this.nmsThreshold
            });

            this.emit('detections', {
                imageId,
                count: finalDetections.length
            });

            this.transition(PipelineState.SEGMENTING);

            const segmentation = segmentationMetrics(
                groundTruthMask,
                predictedMask,
                Math.max(
                    ...groundTruthMask.flat(),
                    ...predictedMask.flat()
                ) + 1
            );

            this.emit('segmentation', {
                imageId,
                meanIoU: segmentation.meanIoU
            });

            this.transition(PipelineState.EVALUATING);

            const evaluation = evaluateDetections(
                finalDetections,
                groundTruth
            );

            const result = {
                imageId,
                dimensions: { width, height },
                detections: finalDetections,
                segmentation,
                evaluation
            };

            this.transition(PipelineState.COMPLETED);

            this.emit('completed', {
                imageId,
                detectionCount: finalDetections.length
            });

            return result;
        } catch (error) {
            if (
                this.#state !== PipelineState.COMPLETED &&
                this.#state !== PipelineState.FAILED
            ) {
                this.transition(PipelineState.FAILED);
            }

            this.emit('errorOccurred', {
                message: error.message,
                timestamp: new Date().toISOString()
            });

            throw new InferenceError(
                'Computer vision pipeline failed.',
                error
            );
        } finally {
            this.#processing = false;
        }
    }
}

// ============================================================
// 10. SECURE RESULT PERSISTENCE
// ============================================================

async function saveResult(destination, result) {
    const absolutePath = path.resolve(destination);
    const directory = path.dirname(absolutePath);

    await fs.mkdir(directory, { recursive: true });

    const temporary = `${absolutePath}.${process.pid}.tmp`;

    try {
        await fs.writeFile(
            temporary,
            JSON.stringify(result, null, 2),
            { encoding: 'utf8', flag: 'wx' }
        );

        await fs.rename(temporary, absolutePath);
    } catch (error) {
        await fs.rm(temporary, { force: true }).catch(() => {});
        throw new InferenceError('Unable to persist analysis.', error);
    }
}

// ============================================================
// 11. EXECUTABLE DEMONSTRATION
// ============================================================

async function main() {
    const service = new ComputerVisionService();

    service.on('stateChanged', event => {
        console.log(`Pipeline: ${event.previous} -> ${event.current}`);
    });

    service.on('detections', event => {
        console.log(`Detections: ${event.count}`);
    });

    service.on('segmentation', event => {
        console.log(`Mean IoU: ${event.meanIoU.toFixed(4)}`);
    });

    const detections = [
        new Detection({
            box: new BoundingBox(20, 20, 150, 150),
            classId: 0,
            confidence: 0.96,
            model: ModelType.YOLO
        }),
        new Detection({
            box: new BoundingBox(25, 25, 148, 148),
            classId: 0,
            confidence: 0.75,
            model: ModelType.YOLO
        }),
        new Detection({
            box: new BoundingBox(200, 50, 300, 180),
            classId: 1,
            confidence: 0.91,
            model: ModelType.YOLO
        })
    ];

    const groundTruth = [
        new Detection({
            box: new BoundingBox(20, 20, 150, 150),
            classId: 0,
            confidence: 1,
            model: ModelType.YOLO
        }),
        new Detection({
            box: new BoundingBox(200, 50, 300, 180),
            classId: 1,
            confidence: 1,
            model: ModelType.YOLO
        })
    ];

    const gtMask = [
        [0, 0, 1, 1],
        [0, 1, 1, 1],
        [2, 2, 2, 0],
        [2, 2, 0, 0]
    ];

    const predMask = [
        [0, 0, 1, 1],
        [0, 1, 1, 0],
        [2, 2, 2, 0],
        [2, 0, 0, 0]
    ];

    const result = await service.analyze({
        imageId: 'traffic-camera-001',
        width: 640,
        height: 480,
        detections,
        groundTruth,
        groundTruthMask: gtMask,
        predictedMask: predMask
    });

    // Faster R-CNN proposal processing.
    const anchors = generateAnchors({
        featureWidth: 4,
        featureHeight: 4,
        stride: 16,
        scales: [32, 64],
        ratios: [0.5, 1, 2]
    });

    const proposalEngine = new FasterRCNNProposalEngine();

    const proposals = proposalEngine.execute(
        anchors,
        anchors.map((_, i) => i % 7 === 0 ? 0.95 : 0.10),
        anchors.map(() => [0, 0, 0, 0]),
        640,
        480
    );

    // Instance segmentation.
    const instances = connectedComponents([
        [0, 1, 1, 0, 0],
        [0, 1, 1, 0, 1],
        [0, 0, 0, 0, 1],
        [1, 1, 0, 0, 0]
    ]);

    // YOLO decoder.
    const decoded = decodeYOLO({
        predictions: [0, 0, 0, 0, 4, 4, -2],
        gridX: 2,
        gridY: 2,
        gridSize: 13,
        imageWidth: 416,
        imageHeight: 416,
        anchors: [[40, 60]]
    });

    console.log('\nADVANCED COMPUTER VISION REPORT');
    console.log(JSON.stringify({
        imageId: result.imageId,
        detectionCount: result.detections.length,
        evaluation: result.evaluation,
        segmentationMeanIoU: result.segmentation.meanIoU,
        generatedAnchors: anchors.length,
        selectedProposals: proposals.length,
        instanceCount: instances.length,
        decodedYOLOBoxes: decoded.length
    }, null, 2));

    if (service.state !== PipelineState.COMPLETED) {
        throw new Error('Pipeline did not complete successfully.');
    }

    console.log('\nAll processing stages completed.');
}

if (require.main === module) {
    main().catch(error => {
        console.error(error.message);

        if (error.cause) {
            console.error('Cause:', error.cause.message);
        }

        process.exitCode = 1;
    });
}

module.exports = {
    BoundingBox,
    Detection,
    ModelType,
    calculateIoU,
    nms,
    decodeYOLO,
    generateAnchors,
    decodeRegression,
    FasterRCNNProposalEngine,
    segmentationMetrics,
    connectedComponents,
    evaluateDetections,
    ComputerVisionService
};
