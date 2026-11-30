#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

/*
 * Advanced Computer Vision: C++17 detection and segmentation engine.
 *
 * Implements:
 * - Bounding-box geometry
 * - IoU and Generalized IoU
 * - YOLO-style prediction decoding
 * - Class-aware Non-Maximum Suppression
 * - Faster R-CNN anchor generation
 * - Region Proposal Network processing
 * - Bounding-box regression
 * - Semantic segmentation evaluation
 * - Instance segmentation connected components
 * - Detection evaluation
 *
 * Compile:
 * g++ -std=c++17 -O2 -Wall -Wextra -pedantic main.cpp -o cv_engine
 */

namespace cv {

constexpr double EPSILON = 1e-12;

enum class ModelType {
    YOLO,
    FASTER_RCNN
};

struct BoundingBox {
    double x1;
    double y1;
    double x2;
    double y2;

    BoundingBox(
        double x1_,
        double y1_,
        double x2_,
        double y2_
    ) : x1(x1_), y1(y1_), x2(x2_), y2(y2_) {

        if (
            !std::isfinite(x1) ||
            !std::isfinite(y1) ||
            !std::isfinite(x2) ||
            !std::isfinite(y2)
        ) {
            throw std::invalid_argument(
                "Bounding-box coordinates must be finite."
            );
        }

        if (x2 <= x1 || y2 <= y1) {
            throw std::invalid_argument(
                "Bounding box must have positive dimensions."
            );
        }
    }

    double width() const {
        return x2 - x1;
    }

    double height() const {
        return y2 - y1;
    }

    double area() const {
        return width() * height();
    }

    std::pair<double, double> center() const {
        return {
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0
        };
    }

    bool clip(int imageWidth, int imageHeight, BoundingBox& result) const {
        const double nx1 = std::max(0.0, x1);
        const double ny1 = std::max(0.0, y1);
        const double nx2 = std::min(
            static_cast<double>(imageWidth), x2
        );
        const double ny2 = std::min(
            static_cast<double>(imageHeight), y2
        );

        if (nx2 <= nx1 || ny2 <= ny1) {
            return false;
        }

        result = BoundingBox(nx1, ny1, nx2, ny2);
        return true;
    }
};

struct Detection {
    BoundingBox box;
    int classId;
    double confidence;
    ModelType model;
    double objectness;

    Detection(
        BoundingBox box_,
        int classId_,
        double confidence_,
        ModelType model_,
        double objectness_ = 1.0
    ) : box(std::move(box_)),
        classId(classId_),
        confidence(confidence_),
        model(model_),
        objectness(objectness_) {

        if (classId < 0) {
            throw std::invalid_argument("Invalid class ID.");
        }

        if (
            !std::isfinite(confidence) ||
            confidence < 0 ||
            confidence > 1
        ) {
            throw std::invalid_argument("Invalid confidence.");
        }

        if (
            !std::isfinite(objectness) ||
            objectness < 0 ||
            objectness > 1
        ) {
            throw std::invalid_argument("Invalid objectness.");
        }
    }
};

double intersectionArea(
    const BoundingBox& a,
    const BoundingBox& b
) {
    const double width = std::max(
        0.0,
        std::min(a.x2, b.x2) - std::max(a.x1, b.x1)
    );

    const double height = std::max(
        0.0,
        std::min(a.y2, b.y2) - std::max(a.y1, b.y1)
    );

    return width * height;
}

double calculateIoU(
    const BoundingBox& a,
    const BoundingBox& b
) {
    const double intersection = intersectionArea(a, b);
    const double unionArea = a.area() + b.area() - intersection;

    return unionArea > EPSILON
        ? intersection / unionArea
        : 0.0;
}

double calculateGIoU(
    const BoundingBox& a,
    const BoundingBox& b
) {
    const double intersection = intersectionArea(a, b);
    const double unionArea = a.area() + b.area() - intersection;

    const double enclosingWidth =
        std::max(a.x2, b.x2) - std::min(a.x1, b.x1);

    const double enclosingHeight =
        std::max(a.y2, b.y2) - std::min(a.y1, b.y1);

    const double enclosingArea =
        enclosingWidth * enclosingHeight;

    if (unionArea <= EPSILON || enclosingArea <= EPSILON) {
        return 0.0;
    }

    return 1.0 -
        (unionArea - intersection) / enclosingArea;
}

double sigmoid(double x) {
    if (x >= 0) {
        const double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }

    const double z = std::exp(x);
    return z / (1.0 + z);
}

// ============================================================
// YOLO DECODER
// ============================================================

std::vector<Detection> decodeYOLO(
    const std::vector<double>& prediction,
    int gridX,
    int gridY,
    int gridSize,
    int imageWidth,
    int imageHeight,
    const std::vector<std::pair<double, double>>& anchors,
    double threshold
) {
    if (
        gridSize <= 0 ||
        imageWidth <= 0 ||
        imageHeight <= 0 ||
        threshold < 0 ||
        threshold > 1 ||
        anchors.empty()
    ) {
        throw std::invalid_argument("Invalid YOLO configuration.");
    }

    const std::size_t expected = anchors.size() * 5;

    if (prediction.size() <= expected) {
        throw std::invalid_argument("Incomplete YOLO prediction.");
    }

    for (double value : prediction) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "Prediction contains non-finite values."
            );
        }
    }

    std::vector<Detection> results;

    for (std::size_t i = 0; i < anchors.size(); ++i) {
        const auto [anchorWidth, anchorHeight] = anchors[i];

        if (anchorWidth <= 0 || anchorHeight <= 0) {
            throw std::invalid_argument("Invalid anchor.");
        }

        const std::size_t offset = i * 5;

        const double tx = prediction[offset];
        const double ty = prediction[offset + 1];
        const double tw = prediction[offset + 2];
        const double th = prediction[offset + 3];

        const double objectness = sigmoid(
            prediction[offset + 4]
        );

        int classId = 0;
        double bestClassProbability = -1;

        for (
            std::size_t c = expected;
            c < prediction.size();
            ++c
        ) {
            const double probability = sigmoid(prediction[c]);

            if (probability > bestClassProbability) {
                bestClassProbability = probability;
                classId = static_cast<int>(c - expected);
            }
        }

        const double confidence =
            objectness * bestClassProbability;

        if (confidence < threshold) {
            continue;
        }

        const double centerX =
            (gridX + sigmoid(tx)) / gridSize * imageWidth;

        const double centerY =
            (gridY + sigmoid(ty)) / gridSize * imageHeight;

        const double width =
            std::exp(std::clamp(tw, -10.0, 10.0))
            * anchorWidth;

        const double height =
            std::exp(std::clamp(th, -10.0, 10.0))
            * anchorHeight;

        BoundingBox predicted(
            centerX - width / 2,
            centerY - height / 2,
            centerX + width / 2,
            centerY + height / 2
        );

        BoundingBox clipped = predicted;

        if (predicted.clip(imageWidth, imageHeight, clipped)) {
            results.emplace_back(
                clipped,
                classId,
                confidence,
                ModelType::YOLO,
                objectness
            );
        }
    }

    return results;
}

// ============================================================
// NON-MAXIMUM SUPPRESSION
// ============================================================

std::vector<Detection> nonMaximumSuppression(
    std::vector<Detection> detections,
    double iouThreshold,
    std::size_t maxDetections,
    bool classAgnostic = false
) {
    if (
        iouThreshold < 0 ||
        iouThreshold > 1 ||
        maxDetections == 0
    ) {
        throw std::invalid_argument("Invalid NMS configuration.");
    }

    std::map<int, std::vector<Detection>> groups;

    for (const auto& detection : detections) {
        const int key = classAgnostic ? -1 : detection.classId;
        groups[key].push_back(detection);
    }

    std::vector<Detection> selected;

    for (auto& [classId, candidates] : groups) {
        (void)classId;

        std::sort(
            candidates.begin(),
            candidates.end(),
            [](const Detection& a, const Detection& b) {
                return a.confidence > b.confidence;
            }
        );

        while (
            !candidates.empty() &&
            selected.size() < maxDetections
        ) {
            Detection best = candidates.front();
            candidates.erase(candidates.begin());

            selected.push_back(best);

            candidates.erase(
                std::remove_if(
                    candidates.begin(),
                    candidates.end(),
                    [&](const Detection& candidate) {
                        return calculateIoU(
                            best.box,
                            candidate.box
                        ) > iouThreshold;
                    }
                ),
                candidates.end()
            );
        }

        if (selected.size() >= maxDetections) {
            break;
        }
    }

    std::sort(
        selected.begin(),
        selected.end(),
        [](const Detection& a, const Detection& b) {
            return a.confidence > b.confidence;
        }
    );

    return selected;
}

// ============================================================
// FASTER R-CNN ANCHOR GENERATION
// ============================================================

struct Anchor {
    BoundingBox box;
    int id;
    int featureX;
    int featureY;
};

std::vector<Anchor> generateAnchors(
    int featureWidth,
    int featureHeight,
    int stride,
    const std::vector<double>& scales,
    const std::vector<double>& aspectRatios
) {
    if (
        featureWidth <= 0 ||
        featureHeight <= 0 ||
        stride <= 0 ||
        scales.empty() ||
        aspectRatios.empty()
    ) {
        throw std::invalid_argument("Invalid anchor configuration.");
    }

    std::vector<Anchor> anchors;

    for (int y = 0; y < featureHeight; ++y) {
        for (int x = 0; x < featureWidth; ++x) {
            const double cx = (x + 0.5) * stride;
            const double cy = (y + 0.5) * stride;

            for (double scale : scales) {
                for (double ratio : aspectRatios) {
                    if (scale <= 0 || ratio <= 0) {
                        throw std::invalid_argument(
                            "Invalid anchor scale or ratio."
                        );
                    }

                    const double width =
                        scale / std::sqrt(ratio);

                    const double height =
                        scale * std::sqrt(ratio);

                    anchors.push_back({
                        BoundingBox(
                            cx - width / 2,
                            cy - height / 2,
                            cx + width / 2,
                            cy + height / 2
                        ),
                        static_cast<int>(anchors.size()),
                        x,
                        y
                    });
                }
            }
        }
    }

    return anchors;
}

BoundingBox decodeRegression(
    const BoundingBox& anchor,
    const std::vector<double>& delta
) {
    if (delta.size() != 4) {
        throw std::invalid_argument(
            "Regression requires four offsets."
        );
    }

    for (double value : delta) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "Non-finite regression offset."
            );
        }
    }

    const auto [cx, cy] = anchor.center();

    const double predictedCx = cx + delta[0] * anchor.width();
    const double predictedCy = cy + delta[1] * anchor.height();

    const double predictedWidth =
        anchor.width() * std::exp(
            std::clamp(delta[2], -10.0, 10.0)
        );

    const double predictedHeight =
        anchor.height() * std::exp(
            std::clamp(delta[3], -10.0, 10.0)
        );

    return BoundingBox(
        predictedCx - predictedWidth / 2,
        predictedCy - predictedHeight / 2,
        predictedCx + predictedWidth / 2,
        predictedCy + predictedHeight / 2
    );
}

// ============================================================
// REGION PROPOSAL NETWORK
// ============================================================

struct Proposal {
    BoundingBox box;
    double score;
    int anchorId;
};

class RegionProposalNetwork {
private:
    std::size_t preNmsLimit_;
    std::size_t postNmsLimit_;
    double threshold_;

public:
    RegionProposalNetwork(
        std::size_t preNmsLimit = 600,
        std::size_t postNmsLimit = 100,
        double threshold = 0.7
    ) :
        preNmsLimit_(preNmsLimit),
        postNmsLimit_(postNmsLimit),
        threshold_(threshold) {

        if (
            preNmsLimit_ == 0 ||
            postNmsLimit_ == 0 ||
            threshold_ < 0 ||
            threshold_ > 1
        ) {
            throw std::invalid_argument(
                "Invalid RPN configuration."
            );
        }
    }

    std::vector<Proposal> generate(
        const std::vector<Anchor>& anchors,
        const std::vector<double>& scores,
        const std::vector<std::vector<double>>& regressions,
        int imageWidth,
        int imageHeight
    ) const {

        if (
            anchors.size() != scores.size() ||
            anchors.size() != regressions.size()
        ) {
            throw std::invalid_argument(
                "RPN prediction sizes do not match."
            );
        }

        std::vector<Proposal> candidates;

        for (std::size_t i = 0; i < anchors.size(); ++i) {
            const double score = scores[i];

            if (
                !std::isfinite(score) ||
                score < 0 ||
                score > 1
            ) {
                throw std::invalid_argument(
                    "Invalid RPN score."
                );
            }

            if (score == 0) {
                continue;
            }

            BoundingBox predicted = decodeRegression(
                anchors[i].box,
                regressions[i]
            );

            BoundingBox clipped = predicted;

            if (
                predicted.clip(imageWidth, imageHeight, clipped)
            ) {
                candidates.push_back({
                    clipped,
                    score,
                    anchors[i].id
                });
            }
        }

        std::sort(
            candidates.begin(),
            candidates.end(),
            [](const Proposal& a, const Proposal& b) {
                return a.score > b.score;
            }
        );

        if (candidates.size() > preNmsLimit_) {
            candidates.resize(preNmsLimit_);
        }

        std::vector<Detection> detections;

        for (const auto& proposal : candidates) {
            detections.emplace_back(
                proposal.box,
                0,
                proposal.score,
                ModelType::FASTER_RCNN
            );
        }

        const auto selected = nonMaximumSuppression(
            detections,
            threshold_,
            postNmsLimit_,
            true
        );

        std::vector<Proposal> results;

        for (const auto& detection : selected) {
            const auto it = std::find_if(
                candidates.begin(),
                candidates.end(),
                [&](const Proposal& proposal) {
                    return
                        proposal.box.x1 == detection.box.x1 &&
                        proposal.box.y1 == detection.box.y1 &&
                        proposal.box.x2 == detection.box.x2 &&
                        proposal.box.y2 == detection.box.y2;
                }
            );

            if (it != candidates.end()) {
                results.push_back(*it);
            }
        }

        return results;
    }
};

// ============================================================
// SEMANTIC SEGMENTATION
// ============================================================

using Mask = std::vector<std::vector<int>>;
using ConfusionMatrix = std::vector<std::vector<std::uint64_t>>;

ConfusionMatrix buildConfusionMatrix(
    const Mask& groundTruth,
    const Mask& prediction,
    int classCount
) {
    if (
        classCount < 2 ||
        groundTruth.empty() ||
        groundTruth.size() != prediction.size()
    ) {
        throw std::invalid_argument("Invalid segmentation masks.");
    }

    const std::size_t width = groundTruth.front().size();

    if (width == 0) {
        throw std::invalid_argument("Empty segmentation mask.");
    }

    ConfusionMatrix matrix(
        classCount,
        std::vector<std::uint64_t>(classCount, 0)
    );

    for (std::size_t y = 0; y < groundTruth.size(); ++y) {
        if (
            groundTruth[y].size() != width ||
            prediction[y].size() != width
        ) {
            throw std::invalid_argument(
                "Segmentation masks must be rectangular."
            );
        }

        for (std::size_t x = 0; x < width; ++x) {
            const int gt = groundTruth[y][x];
            const int pred = prediction[y][x];

            if (
                gt < 0 || gt >= classCount ||
                pred < 0 || pred >= classCount
            ) {
                throw std::invalid_argument(
                    "Segmentation class outside valid range."
                );
            }

            ++matrix[gt][pred];
        }
    }

    return matrix;
}

struct SegmentationMetrics {
    std::vector<double> iou;
    std::vector<double> dice;
    double meanIoU;
};

SegmentationMetrics calculateSegmentationMetrics(
    const ConfusionMatrix& matrix
) {
    const std::size_t classes = matrix.size();

    if (
        classes == 0 ||
        std::any_of(
            matrix.begin(),
            matrix.end(),
            [classes](const auto& row) {
                return row.size() != classes;
            }
        )
    ) {
        throw std::invalid_argument(
            "Confusion matrix must be square."
        );
    }

    SegmentationMetrics result;
    result.meanIoU = 0;

    double iouSum = 0;
    std::size_t presentClasses = 0;

    for (std::size_t c = 0; c < classes; ++c) {
        std::uint64_t tp = matrix[c][c];
        std::uint64_t fp = 0;
        std::uint64_t fn = 0;

        for (std::size_t row = 0; row < classes; ++row) {
            fp += matrix[row][c];
            fn += matrix[c][row];
        }

        fp -= tp;
        fn -= tp;

        const double unionValue =
            static_cast<double>(tp + fp + fn);

        const double denominator =
            static_cast<double>(2 * tp + fp + fn);

        const double iou = unionValue
            ? static_cast<double>(tp) / unionValue
            : 0.0;

        const double dice = denominator
            ? static_cast<double>(2 * tp) / denominator
            : 0.0;

        result.iou.push_back(iou);
        result.dice.push_back(dice);

        const std::uint64_t support = std::accumulate(
            matrix[c].begin(),
            matrix[c].end(),
            std::uint64_t{0}
        );

        if (support > 0) {
            iouSum += iou;
            ++presentClasses;
        }
    }

    result.meanIoU = presentClasses
        ? iouSum / presentClasses
        : 0.0;

    return result;
}

// ============================================================
// INSTANCE SEGMENTATION
// ============================================================

using Pixel = std::pair<int, int>;
using Components = std::vector<std::vector<Pixel>>;

Components connectedComponents(const Mask& mask) {
    if (mask.empty() || mask.front().empty()) {
        throw std::invalid_argument("Binary mask cannot be empty.");
    }

    const int height = static_cast<int>(mask.size());
    const int width = static_cast<int>(mask.front().size());

    for (const auto& row : mask) {
        if (static_cast<int>(row.size()) != width) {
            throw std::invalid_argument(
                "Binary mask must be rectangular."
            );
        }

        for (int value : row) {
            if (value != 0 && value != 1) {
                throw std::invalid_argument(
                    "Binary mask accepts only 0 and 1."
                );
            }
        }
    }

    std::vector<std::vector<bool>> visited(
        height,
        std::vector<bool>(width, false)
    );

    Components components;

    const int dx[] = {-1, 1, 0, 0};
    const int dy[] = {0, 0, -1, 1};

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (mask[y][x] == 0 || visited[y][x]) {
                continue;
            }

            std::queue<Pixel> pending;
            std::vector<Pixel> component;

            pending.push({y, x});
            visited[y][x] = true;

            while (!pending.empty()) {
                const auto [cy, cx] = pending.front();
                pending.pop();

                component.push_back({cy, cx});

                for (int direction = 0; direction < 4; ++direction) {
                    const int ny = cy + dy[direction];
                    const int nx = cx + dx[direction];

                    if (
                        ny >= 0 && ny < height &&
                        nx >= 0 && nx < width &&
                        mask[ny][nx] == 1 &&
                        !visited[ny][nx]
                    ) {
                        visited[ny][nx] = true;
                        pending.push({ny, nx});
                    }
                }
            }

            components.push_back(std::move(component));
        }
    }

    return components;
}

// ============================================================
// DETECTION EVALUATION
// ============================================================

struct Evaluation {
    int truePositives = 0;
    int falsePositives = 0;
    int falseNegatives = 0;

    double precision() const {
        const int total = truePositives + falsePositives;

        return total
            ? static_cast<double>(truePositives) / total
            : 0.0;
    }

    double recall() const {
        const int total = truePositives + falseNegatives;

        return total
            ? static_cast<double>(truePositives) / total
            : 0.0;
    }

    double f1() const {
        const double p = precision();
        const double r = recall();

        return p + r > 0
            ? 2 * p * r / (p + r)
            : 0.0;
    }
};

Evaluation evaluateDetections(
    std::vector<Detection> predictions,
    const std::vector<Detection>& groundTruth,
    double threshold = 0.5
) {
    if (threshold < 0 || threshold > 1) {
        throw std::invalid_argument("Invalid IoU threshold.");
    }

    std::sort(
        predictions.begin(),
        predictions.end(),
        [](const Detection& a, const Detection& b) {
            return a.confidence > b.confidence;
        }
    );

    std::vector<bool> matched(groundTruth.size(), false);
    Evaluation result;

    for (const auto& prediction : predictions) {
        double bestIoU = 0;
        int bestIndex = -1;

        for (std::size_t i = 0; i < groundTruth.size(); ++i) {
            if (
                matched[i] ||
                prediction.classId != groundTruth[i].classId
            ) {
                continue;
            }

            const double iou = calculateIoU(
                prediction.box,
                groundTruth[i].box
            );

            if (iou > bestIoU) {
                bestIoU = iou;
                bestIndex = static_cast<int>(i);
            }
        }

        if (bestIndex >= 0 && bestIoU >= threshold) {
            ++result.truePositives;
            matched[bestIndex] = true;
        } else {
            ++result.falsePositives;
        }
    }

    result.falseNegatives =
        static_cast<int>(groundTruth.size())
        - result.truePositives;

    return result;
}

// ============================================================
// COMPUTER VISION GOVERNANCE AND EXECUTION ENGINE
// ============================================================

class VisionEngine {
private:
    double confidenceThreshold_;
    double nmsThreshold_;

public:
    VisionEngine(
        double confidenceThreshold = 0.25,
        double nmsThreshold = 0.45
    ) :
        confidenceThreshold_(confidenceThreshold),
        nmsThreshold_(nmsThreshold) {

        if (
            confidenceThreshold_ < 0 ||
            confidenceThreshold_ > 1 ||
            nmsThreshold_ < 0 ||
            nmsThreshold_ > 1
        ) {
            throw std::invalid_argument(
                "Invalid vision engine thresholds."
            );
        }
    }

    std::vector<Detection> processYOLO(
        const std::vector<Detection>& raw,
        int width,
        int height
    ) const {
        std::vector<Detection> valid;

        for (const auto& detection : raw) {
            if (
                detection.model != ModelType::YOLO ||
                detection.confidence < confidenceThreshold_
            ) {
                continue;
            }

            BoundingBox clipped = detection.box;

            if (detection.box.clip(width, height, clipped)) {
                valid.emplace_back(
                    clipped,
                    detection.classId,
                    detection.confidence,
                    detection.model,
                    detection.objectness
                );
            }
        }

        return nonMaximumSuppression(
            std::move(valid),
            nmsThreshold_,
            100
        );
    }
};

} // namespace cv

// ============================================================
// EXECUTABLE SCENARIO
// ============================================================

int main() {
    using namespace cv;

    try {
        std::cout << std::fixed << std::setprecision(4);

        std::cout << "ADVANCED COMPUTER VISION ENGINE\n";
        std::cout << "========================================\n";

        // YOLO detection processing.
        std::vector<Detection> detections = {
            {
                BoundingBox(20, 20, 150, 150),
                0, 0.96, ModelType::YOLO
            },
            {
                BoundingBox(25, 25, 148, 148),
                0, 0.78, ModelType::YOLO
            },
            {
                BoundingBox(200, 50, 300, 180),
                1, 0.91, ModelType::YOLO
            }
        };

        VisionEngine engine(0.25, 0.45);

        const auto finalDetections = engine.processYOLO(
            detections,
            640,
            480
        );

        std::cout << "\nYOLO RESULTS\n";

        for (const auto& detection : finalDetections) {
            std::cout
                << "Class: " << detection.classId
                << ", Confidence: " << detection.confidence
                << ", IoU area: " << detection.box.area()
                << '\n';
        }

        // Faster R-CNN anchors.
        const auto anchors = generateAnchors(
            4,
            4,
            16,
            {32, 64},
            {0.5, 1.0, 2.0}
        );

        std::vector<double> scores;
        std::vector<std::vector<double>> regressions;

        for (std::size_t i = 0; i < anchors.size(); ++i) {
            scores.push_back(i % 7 == 0 ? 0.95 : 0.10);
            regressions.push_back({0, 0, 0, 0});
        }

        RegionProposalNetwork rpn(600, 100, 0.7);

        const auto proposals = rpn.generate(
            anchors,
            scores,
            regressions,
            640,
            480
        );

        std::cout << "\nFASTER R-CNN RESULTS\n";
        std::cout << "Generated anchors: " << anchors.size() << '\n';
        std::cout << "Selected proposals: " << proposals.size() << '\n';

        // YOLO prediction decoding.
        const auto decoded = decodeYOLO(
            {0, 0, 0, 0, 4, 4, -2},
            2,
            2,
            13,
            416,
            416,
            {{40, 60}},
            0.25
        );

        std::cout << "Decoded YOLO boxes: "
                  << decoded.size() << '\n';

        // Semantic segmentation.
        const Mask groundTruth = {
            {0, 0, 1, 1},
            {0, 1, 1, 1},
            {2, 2, 2, 0},
            {2, 2, 0, 0}
        };

        const Mask prediction = {
            {0, 0, 1, 1},
            {0, 1, 1, 0},
            {2, 2, 2, 0},
            {2, 0, 0, 0}
        };

        const auto matrix = buildConfusionMatrix(
            groundTruth,
            prediction,
            3
        );

        const auto segmentation =
            calculateSegmentationMetrics(matrix);

        std::cout << "\nSEMANTIC SEGMENTATION\n";

        for (std::size_t i = 0; i < segmentation.iou.size(); ++i) {
            std::cout
                << "Class " << i
                << " IoU: " << segmentation.iou[i]
                << ", Dice: " << segmentation.dice[i]
                << '\n';
        }

        std::cout << "Mean IoU: "
                  << segmentation.meanIoU << '\n';

        // Instance segmentation.
        const Mask binaryMask = {
            {0, 1, 1, 0, 0},
            {0, 1, 1, 0, 1},
            {0, 0, 0, 0, 1},
            {1, 1, 0, 0, 0}
        };

        const auto instances = connectedComponents(binaryMask);

        std::cout << "\nINSTANCE SEGMENTATION\n";
        std::cout << "Connected instances: "
                  << instances.size() << '\n';

        // Detection evaluation.
        std::vector<Detection> targets = {
            {
                BoundingBox(20, 20, 150, 150),
                0, 1.0, ModelType::YOLO
            },
            {
                BoundingBox(200, 50, 300, 180),
                1, 1.0, ModelType::YOLO
            }
        };

        const auto evaluation = evaluateDetections(
            finalDetections,
            targets
        );

        std::cout << "\nDETECTION EVALUATION\n";
        std::cout << "TP: " << evaluation.truePositives << '\n';
        std::cout << "FP: " << evaluation.falsePositives << '\n';
        std::cout << "FN: " << evaluation.falseNegatives << '\n';
        std::cout << "Precision: " << evaluation.precision() << '\n';
        std::cout << "Recall: " << evaluation.recall() << '\n';
        std::cout << "F1: " << evaluation.f1() << '\n';

        if (
            finalDetections.size() != 2 ||
            proposals.empty() ||
            instances.size() != 3 ||
            evaluation.truePositives != 2
        ) {
            throw std::runtime_error(
                "Computer vision validation failed."
            );
        }

        std::cout << "\nAll validation checks passed.\n";

        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "ENGINE ERROR: "
                  << error.what() << '\n';

        return 1;
    }
}
