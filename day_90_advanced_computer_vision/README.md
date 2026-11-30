# Advanced Computer Vision: YOLO, Faster R-CNN, and Image Segmentation

## 1. Technical Scope

This project implements three important areas of modern computer vision:

- Object detection using YOLO-style prediction decoding.
- Region-based object detection using Faster R-CNN.
- Image segmentation using semantic and instance segmentation techniques.

The five implementations use Python, JavaScript, C++17, Java 17, and PostgreSQL to demonstrate different aspects of computer vision engineering.

The implementations focus on bounding-box geometry, prediction processing, region proposals, segmentation evaluation, dataset management, model governance, and inference workflows.

The implementations use deterministic example predictions rather than pretrained neural-network weights. They demonstrate the mathematical and software-engineering stages surrounding neural-network inference.

## 2. Object Detection Fundamentals

Object detection identifies objects within an image and estimates their locations.

A detection normally contains:

| Attribute | Description |
|---|---|
| Bounding box | Spatial location of an object |
| Class ID | Predicted object category |
| Confidence | Combined detection confidence |
| Objectness | Probability that an object occupies a predicted region |
| Model | Detection architecture producing the prediction |

A bounding box uses four coordinates:

- `x1`: left boundary.
- `y1`: upper boundary.
- `x2`: right boundary.
- `y2`: lower boundary.

Its area is:

\[
A=(x_2-x_1)(y_2-y_1)
\]

The box center is:

\[
c_x=\frac{x_1+x_2}{2}
\]

\[
c_y=\frac{y_1+y_2}{2}
\]

All implementations validate positive dimensions and finite coordinates.

Coordinates are clipped to image boundaries before detections are accepted.

## 3. Intersection over Union

Intersection over Union measures the spatial overlap between two bounding boxes.

\[
IoU=\frac{A\cap B}{A\cup B}
\]

Interpretation:

| IoU | Interpretation |
|---|---|
| 0.0 | No overlap |
| 0.25 | Limited overlap |
| 0.50 | Moderate overlap |
| 0.75 | Strong overlap |
| 1.0 | Identical boxes |

IoU is used in:

- Bounding-box localization evaluation.
- Non-Maximum Suppression.
- Detection matching.
- Region proposal filtering.
- Object detection benchmark evaluation.

The Python, C++, and Java implementations also calculate Generalized IoU.

Generalized IoU introduces the smallest enclosing region:

\[
GIoU=IoU-\frac{C-U}{C}
\]

Where:

- \(C\) is the enclosing area.
- \(U\) is the union area.

Unlike ordinary IoU, GIoU can provide a meaningful localization measure when boxes do not overlap.

## 4. YOLO: You Only Look Once

<AsyncImageGroup query={["YOLO object detection bounding boxes computer vision example","YOLO grid anchor based object detection architecture diagram","YOLO feature pyramid multiscale object detection illustration"]} aspectRatio="5:4" layout="bento"/>

YOLO is a family of single-stage object detection architectures.

A single-stage detector predicts object locations and class information directly from image features.

Its principal characteristic is that it does not require the separate region-proposal stage used by Faster R-CNN.

### 4.1 Detection workflow

The conceptual workflow is:

Image

→ Image preprocessing

→ Backbone feature extraction

→ Neck and multiscale feature aggregation

→ Detection head

→ Bounding-box decoding

→ Confidence filtering

→ Non-Maximum Suppression

→ Final detections

### 4.2 Backbone

The backbone extracts visual features from the image.

Typical features include:

- Edges.
- Textures.
- Shapes.
- Object parts.
- Higher-level semantic representations.

Convolutional neural networks are commonly used for this purpose.

Modern YOLO implementations may use CSP-style feature extraction, residual connections, efficient convolutional blocks, or other backbone designs.

### 4.3 Feature pyramid and neck

Objects can have significantly different sizes.

A small pedestrian and a large vehicle require different spatial feature resolutions.

Feature aggregation combines information from different network stages.

Common architectural concepts include:

- Feature Pyramid Networks.
- Path Aggregation Networks.
- Multiscale feature fusion.
- Spatial pyramid pooling.

The neck improves the availability of both fine-grained spatial information and higher-level semantic information.

### 4.4 Detection head

The detection head predicts information about objects.

Depending on the YOLO version, outputs may include:

- Bounding-box coordinates.
- Objectness scores.
- Class probabilities.
- Distribution-based localization values.
- Additional task-specific outputs.

The Python, JavaScript, C++, and Java examples implement a simplified anchor-based YOLO decoder.

For an anchor-based prediction, center coordinates are calculated using:

\[
b_x=(\sigma(t_x)+g_x)\times\frac{W}{S}
\]

\[
b_y=(\sigma(t_y)+g_y)\times\frac{H}{S}
\]

Where:

- \(\sigma\) is the sigmoid function.
- \(t_x,t_y\) are predicted offsets.
- \(g_x,g_y\) identify the grid location.
- \(W,H\) represent image dimensions.
- \(S\) represents grid size.

Width and height are decoded using anchor dimensions:

\[
b_w=a_w e^{t_w}
\]

\[
b_h=a_h e^{t_h}
\]

The implementation limits exponential inputs to avoid numerical overflow.

### 4.5 Confidence calculation

The simplified implementation calculates:

\[
Confidence=P(Object)\times P(Class\mid Object)
\]

A confidence threshold removes low-confidence predictions.

This reduces unnecessary downstream processing.

### 4.6 Anchor-based and anchor-free YOLO

Anchor-based detectors use predefined reference boxes.

Anchor-free detectors predict object locations without requiring the same predefined anchor-box mechanism.

The distinction matters when studying:

- Anchor selection.
- Dataset-specific object dimensions.
- Localization regression.
- Prediction-head design.
- Training complexity.
- Inference efficiency.

The provided decoder implements an anchor-based formulation. It should not be interpreted as a decoder for every modern YOLO release.

### 4.7 Non-Maximum Suppression

<AsyncImage query="object detection non maximum suppression overlapping bounding boxes before and after NMS diagram" aspectRatio="16:9" width="100%"/>

Multiple predictions may describe the same object.

Non-Maximum Suppression removes redundant overlapping detections.

Its workflow:

1. Group detections by class when using class-aware NMS.
2. Sort predictions by confidence.
3. Select the highest-confidence prediction.
4. Calculate its IoU with remaining predictions.
5. Suppress boxes exceeding the configured overlap threshold.
6. Continue until candidates are exhausted or the detection limit is reached.

The implementations support:

- Class-aware suppression.
- Class-agnostic suppression.
- Configurable IoU thresholds.
- Maximum detection limits.

The basic greedy implementation has quadratic worst-case time complexity.

Optimized production systems may use vectorized operations, GPU kernels, batched NMS, or alternative suppression methods.

## 5. Faster R-CNN

<AsyncImageGroup query={["Faster R CNN architecture backbone RPN ROI pooling classification regression diagram","Faster R CNN region proposal network anchor boxes illustration","Faster R CNN ROI pooling object detection architecture"]} aspectRatio="5:4" layout="bento"/>

Faster R-CNN is a two-stage object detection architecture.

Unlike YOLO, it explicitly generates candidate object regions before performing final object classification and localization.

Its central innovation is the Region Proposal Network.

### 5.1 Architecture

Image

→ Backbone

→ Shared feature map

→ Region Proposal Network

→ Region proposals

→ RoI feature extraction

→ Classification and bounding-box regression

→ Final detections

### 5.2 Region Proposal Network

The Region Proposal Network, or RPN, predicts whether predefined anchor regions contain objects.

It also predicts bounding-box adjustments.

The RPN performs two principal tasks:

- Objectness classification.
- Bounding-box regression.

Objectness determines whether an anchor is likely to contain an object.

Regression improves the anchor's spatial alignment.

### 5.3 Anchor generation

Anchors are generated at different feature-map locations.

Their dimensions depend on:

- Anchor scale.
- Aspect ratio.
- Feature-map stride.
- Spatial feature location.

For scale \(s\) and aspect ratio \(r\):

\[
w=\frac{s}{\sqrt{r}}
\]

\[
h=s\sqrt{r}
\]

The implementation generates anchors for multiple scales and aspect ratios.

It also records the feature-map coordinates and anchor identifier.

### 5.4 Bounding-box regression

The RPN predicts four localization adjustments:

\[
t_x,t_y,t_w,t_h
\]

The center coordinates are adjusted relative to anchor dimensions:

\[
x'=x+t_xw
\]

\[
y'=y+t_yh
\]

The predicted dimensions are:

\[
w'=we^{t_w}
\]

\[
h'=he^{t_h}
\]

This produces refined region proposals.

### 5.5 Proposal filtering

The RPN can produce many candidate regions.

The proposal-processing stage:

- Validates objectness scores.
- Decodes regression outputs.
- Clips proposals to image dimensions.
- Sorts candidates by objectness.
- Applies a pre-NMS limit.
- Applies NMS.
- Retains the highest-quality proposals.

The Python, JavaScript, C++, and Java implementations contain this workflow.

### 5.6 Region of Interest pooling

RoI pooling extracts fixed-size features from variable-sized proposed regions.

This allows candidate regions with different dimensions to be processed by a downstream classification head.

The Python implementation includes simplified single-channel max RoI pooling.

Its inputs are:

- A feature map.
- An RoI bounding box.
- Desired pooled height.
- Desired pooled width.

It partitions the region into spatial bins and selects the maximum feature value in each bin.

RoI pooling uses quantized spatial boundaries.

RoI Align is a related technique that reduces spatial quantization through more precise sampling and interpolation.

The implementation demonstrates RoI pooling rather than a complete RoI Align implementation.

### 5.7 YOLO versus Faster R-CNN

| Characteristic | YOLO | Faster R-CNN |
|---|---|---|
| Architecture | Single-stage | Two-stage |
| Proposal mechanism | Direct detection prediction | RPN |
| Main prediction workflow | Detection head | RPN and RoI head |
| Anchor mechanism | Version-dependent | RPN anchors |
| Proposal filtering | Detection post-processing | Proposal selection |
| Typical strength | Efficient detection pipeline | Explicit region-based processing |
| Main components | Backbone, neck, head | Backbone, RPN, RoI head |
| Main output | Object detections | Object detections |

Performance depends on the architecture version, input resolution, hardware, dataset, training configuration, and inference implementation.

Neither architecture is universally superior.

## 6. Image Segmentation

<AsyncImageGroup query={["semantic segmentation street scene road car pedestrian colored pixel masks","instance segmentation multiple individual objects mask visualization","semantic segmentation versus instance segmentation comparison diagram"]} aspectRatio="5:4" layout="bento"/>

Image segmentation assigns semantic or instance-level information to image pixels.

Unlike ordinary object detection, which describes objects through bounding boxes, segmentation identifies the spatial regions occupied by objects or categories.

Two major segmentation approaches are implemented.

### 6.1 Semantic segmentation

Semantic segmentation assigns a class label to every pixel.

For example:

- Road.
- Vehicle.
- Pedestrian.
- Building.
- Sky.
- Vegetation.

Pixels belonging to the same category receive the same semantic class, even when they represent different physical objects.

A semantic segmentation model commonly produces a tensor of class scores for every pixel.

For pixel \((x,y)\):

\[
\hat{c}_{x,y}
=
\arg\max_c P(c\mid x,y)
\]

The resulting prediction is a class-index mask.

### 6.2 Instance segmentation

Instance segmentation identifies individual object instances.

Two people belonging to the same semantic category receive different instance identifiers.

For example:

| Pixel region | Semantic class | Instance ID |
|---|---|---|
| First pedestrian | Person | 1 |
| Second pedestrian | Person | 2 |
| First vehicle | Vehicle | 3 |
| Second vehicle | Vehicle | 4 |

Instance segmentation combines semantic recognition with object separation.

### 6.3 Connected components

The implementations demonstrate a simplified instance-separation algorithm using binary masks.

Connected-component labeling groups neighboring foreground pixels.

The implementation uses four-connectivity:

- Up.
- Down.
- Left.
- Right.

A stack-based traversal marks visited pixels.

The algorithm operates in:

\[
O(H\times W)
\]

Where \(H\) and \(W\) represent mask dimensions.

This is a classical image-processing technique.

It is not a replacement for learned instance segmentation.

Real images can contain touching objects that connected-component analysis cannot distinguish without additional information.

### 6.4 Mask R-CNN

Mask R-CNN extends the Faster R-CNN architecture.

Its principal components include:

- Backbone.
- Feature pyramid.
- Region Proposal Network.
- RoI Align.
- Classification head.
- Bounding-box regression head.
- Instance mask prediction head.

The architecture predicts an individual segmentation mask for each detected object.

The PostgreSQL implementation supports `MASK_RCNN` as a model family and stores individual instance-mask results.

It does not implement Mask R-CNN neural-network training or inference.

## 7. Segmentation Evaluation

Segmentation evaluation compares predicted masks with ground-truth masks.

The implementations use a confusion matrix.

Rows represent ground-truth classes, while columns represent predicted classes.

For a class:

- True Positive: correctly predicted class pixels.
- False Positive: pixels incorrectly assigned to the class.
- False Negative: actual class pixels missed by the model.

### 7.1 Intersection over Union

\[
IoU=\frac{TP}{TP+FP+FN}
\]

Mean IoU calculates the average class IoU over classes present in the ground truth:

\[
mIoU=\frac{1}{C}\sum_{c=1}^{C}IoU_c
\]

The implementations exclude classes absent from the ground-truth mask when calculating the mean.

### 7.2 Dice coefficient

\[
Dice=\frac{2TP}{2TP+FP+FN}
\]

Dice is particularly useful for measuring overlap in segmentation tasks.

It places greater emphasis on correctly overlapping regions.

### 7.3 Precision and recall

\[
Precision=\frac{TP}{TP+FP}
\]

\[
Recall=\frac{TP}{TP+FN}
\]

Precision measures the reliability of predicted class assignments.

Recall measures how much of the actual class region was identified.

### 7.4 Metric distinctions

| Metric | Primary purpose |
|---|---|
| IoU | Spatial overlap |
| Mean IoU | Average class-level overlap |
| Dice | Segmentation overlap |
| Precision | False-positive control |
| Recall | False-negative control |
| F1-score | Precision-recall balance |
| mAP | Object detection precision across confidence thresholds |

Detection mAP and segmentation IoU are not interchangeable.

They evaluate different aspects of model performance.

## 8. Object Detection Evaluation

The five implementations include detection matching based on confidence and IoU.

The evaluator:

1. Sorts predictions by confidence.
2. Searches for an unmatched ground-truth box of the same class.
3. Finds the highest IoU.
4. Accepts a match when the threshold is satisfied.
5. Counts unmatched predictions as false positives.
6. Counts unmatched ground-truth objects as false negatives.

The resulting metrics are:

\[
Precision=\frac{TP}{TP+FP}
\]

\[
Recall=\frac{TP}{TP+FN}
\]

\[
F1=\frac{2PR}{P+R}
\]

This simplified evaluator produces a single-threshold precision and recall report.

It does not calculate complete COCO-style or Pascal VOC-style mAP.

A complete benchmark evaluator requires precision-recall integration, multiple IoU thresholds where applicable, class-specific matching, and the relevant dataset evaluation conventions.

## 9. Python Implementation

The Python implementation provides a mathematical and algorithmic view of computer vision.

### Main components

| Component | Implementation |
|---|---|
| Geometry | `BoundingBox` |
| Detection model | `Detection` |
| YOLO | `decode_yolo_prediction()` |
| Suppression | `non_maximum_suppression()` |
| Faster R-CNN | `RegionProposalNetwork` |
| Anchors | `generate_anchors()` |
| Regression | `decode_box_regression()` |
| RoI processing | `roi_max_pool()` |
| Semantic segmentation | `confusion_matrix()` |
| Segmentation evaluation | `calculate_segmentation_metrics()` |
| Instance segmentation | `connected_components()` |
| Detection evaluation | `evaluate_detections()` |
| Pipeline | `ComputerVisionPipeline` |

### Engineering decisions

- Dataclasses represent immutable and structured prediction records.
- Enums distinguish detection model families.
- Type annotations improve readability.
- Exceptions reject invalid inputs.
- Standard-library JSON provides result serialization.
- Atomic file replacement reduces the risk of partially written output.
- Assertions verify important processing results.

The script uses standard-library functionality and does not require NumPy, OpenCV, PyTorch, or TensorFlow.

## 10. JavaScript Implementation

The JavaScript implementation emphasizes event-driven processing and asynchronous execution.

### Main components

| Component | Responsibility |
|---|---|
| `BoundingBox` | Immutable spatial representation |
| `Detection` | Validated prediction |
| `nms()` | Detection suppression |
| `decodeYOLO()` | YOLO prediction decoding |
| `FasterRCNNProposalEngine` | RPN processing |
| `segmentationMetrics()` | Pixel-level evaluation |
| `connectedComponents()` | Instance-region extraction |
| `ComputerVisionService` | Asynchronous orchestration |

### Event-driven processing

The service extends Node.js `EventEmitter`.

It emits events when:

- Pipeline state changes.
- Detection processing completes.
- Segmentation metrics become available.
- An error occurs.
- The complete analysis finishes.

The processing state machine is:

CREATED

→ VALIDATING

→ DETECTING

→ SEGMENTING

→ EVALUATING

→ COMPLETED

A failed stage moves the pipeline into `FAILED`.

Terminal states cannot be reused for another analysis.

A new service instance is created for each processing operation.

The implementation also uses private class fields for state protection and asynchronous file operations for result persistence.

## 11. C++17 Implementation

The C++ implementation emphasizes computational efficiency and explicit data structures.

### Main components

| Component | Responsibility |
|---|---|
| `BoundingBox` | Spatial geometry |
| `Detection` | Detection records |
| `calculateIoU()` | Overlap calculation |
| `nonMaximumSuppression()` | Candidate filtering |
| `generateAnchors()` | RPN anchor generation |
| `decodeRegression()` | Bounding-box adjustment |
| `RegionProposalNetwork` | Proposal selection |
| `buildConfusionMatrix()` | Segmentation evaluation data |
| `connectedComponents()` | Binary region extraction |
| `VisionEngine` | Detection processing |

### Engineering decisions

The implementation uses:

- `std::vector` for dynamic collections.
- `std::map` for class-based detection grouping.
- `std::queue` for breadth-first connected-component traversal.
- `std::sort` for confidence ordering.
- `std::remove_if` for candidate filtering.
- `std::clamp` for numerical bounds.
- Exceptions for invalid input and failed operations.

The connected-component implementation uses breadth-first traversal.

The RPN implementation separates anchor generation, regression decoding, and proposal filtering.

The program requires no third-party dependencies.

## 12. Java 17 Implementation

The Java implementation focuses on enterprise application architecture.

### Main components

| Component | Responsibility |
|---|---|
| `BoundingBox` record | Immutable geometry |
| `Detection` record | Validated predictions |
| `ModelPolicy` record | Inference configuration |
| `YOLOService` | YOLO prediction processing |
| `AnchorGenerator` | Faster R-CNN anchors |
| `BoundingBoxRegressor` | Regression decoding |
| `RegionProposalService` | RPN workflow |
| `SegmentationService` | Semantic segmentation evaluation |
| `InstanceSegmentationService` | Instance extraction |
| `DetectionEvaluationService` | Detection evaluation |
| `PipelineStateMachine` | Controlled transitions |
| `ComputerVisionApplicationService` | Application orchestration |

### Enterprise design characteristics

Records provide concise immutable domain types.

The services separate computational responsibilities.

Model policies centralize confidence, NMS, and detection limits.

The state machine prevents invalid processing transitions.

Custom exceptions distinguish validation failures from pipeline failures.

Java collections and streams support filtering, grouping, ordering, and aggregation.

The implementation demonstrates how computer vision algorithms can be organized into maintainable application services.

## 13. PostgreSQL Data Architecture

The PostgreSQL implementation provides persistent storage and governance for a computer vision platform.

Its relational structure separates image data, annotations, models, predictions, segmentation outputs, and evaluation records.

### 13.1 Entity relationship

Organizations

→ Users

→ Projects

→ Datasets

→ Image Assets

→ Annotations

→ Object Classes

→ Model Versions

→ Model Approvals

→ Inference Runs

→ Detection Results

→ Region Proposals

→ Segmentation Results

→ Evaluation Metrics

→ Audit Records

### 13.2 Principal tables

| Table | Purpose |
|---|---|
| `organizations` | Organization records |
| `users` | User identity and access roles |
| `projects` | Computer vision projects |
| `datasets` | Dataset versions and splits |
| `image_assets` | Image metadata and storage identifiers |
| `object_classes` | Class taxonomy |
| `annotations` | Ground-truth annotations |
| `model_versions` | Model registry |
| `model_approvals` | Model approval decisions |
| `inference_runs` | Inference execution history |
| `detection_results` | Predicted bounding boxes |
| `region_proposals` | Faster R-CNN proposals |
| `segmentation_results` | Semantic and instance masks |
| `evaluation_metrics` | Model evaluation values |
| `audit_log` | Operational audit history |

### 13.3 Data integrity

The database uses:

- Primary keys.
- Foreign keys.
- Unique constraints.
- Check constraints.
- Indexes.
- Triggers.
- Stored functions.
- Stored procedures.
- Transactions.

Detection-coordinate validation ensures that predicted boxes remain within image boundaries.

Annotation validation ensures that the selected object class belongs to the same project as the image.

Run-state validation prevents completed, failed, and cancelled runs from being reopened.

Model approval synchronization updates the model registry when an approval decision changes.

### 13.4 Model eligibility

Model eligibility is separate from model registration.

A registered model is not automatically eligible for inference.

The `is_model_eligible()` function checks approval state and the active status of its creator.

The `create_inference_run()` procedure validates model approval, project membership, dataset membership, user status, and batch size before creating a run.

### 13.5 Detection storage

Each detection stores:

- Image identifier.
- Inference run identifier.
- Class identifier.
- Four bounding-box coordinates.
- Confidence.
- Objectness.
- Detection architecture.

The `detection_report` view joins prediction records with project, model, image, and class information.

### 13.6 Segmentation storage

Segmentation masks are represented by storage keys rather than storing large binary image arrays directly in relational tables.

The database retains metadata about:

- Segmentation mode.
- Class.
- Pixel count.
- Instance identifier.
- Confidence.
- Source image.
- Inference run.

This approach separates large image artifacts from relational metadata.

### 13.7 Performance considerations

Indexes support:

- Dataset image retrieval.
- Class-based detection queries.
- Confidence ordering.
- Model-run history.
- Segmentation reporting.
- Evaluation aggregation.
- Audit history.

For very large datasets, additional improvements may include table partitioning by inference date, batch insertion, object storage integration, and carefully designed materialized views.

## 14. Important Technical Distinctions

The three computer vision tasks should not be treated as interchangeable.

| Concept | Input | Output | Main purpose |
|---|---|---|---|
| Object detection | Image | Classes and bounding boxes | Identify object locations |
| Semantic segmentation | Image | Per-pixel class mask | Identify category regions |
| Instance segmentation | Image | Individual object masks | Separate object instances |

Likewise, the two detection architectures use different processing mechanisms.

| Concept | YOLO | Faster R-CNN |
|---|---|---|
| Detection approach | Single-stage | Two-stage |
| Region proposals | No separate RPN stage | Explicit RPN |
| Main classification | Detection head | RoI classification head |
| Localization | Detection-head regression | RPN and RoI regression |
| Post-processing | NMS or architecture-specific alternative | Proposal and detection filtering |

Mask R-CNN adds instance-mask prediction to a region-based detection architecture.

It is not simply another name for semantic segmentation.

## 15. Practical Processing Workflow

A practical image-analysis workflow can be represented as:

Image acquisition

→ Image integrity validation

→ Image resizing and normalization

→ Model selection

→ Feature extraction

→ Detection or segmentation prediction

→ Prediction decoding

→ Coordinate validation

→ NMS or mask post-processing

→ Evaluation

→ Result persistence

→ Audit and reporting

### Model selection considerations

YOLO may be suitable when efficient single-stage detection is a priority.

Faster R-CNN provides an explicit region-proposal and classification workflow.

Mask R-CNN is relevant when individual object masks are required.

Semantic segmentation architectures are appropriate when every image pixel needs a category assignment.

Model selection should account for:

- Detection accuracy.
- Segmentation quality.
- Inference latency.
- GPU memory.
- Input resolution.
- Object-size distribution.
- Dataset size.
- Annotation quality.
- Deployment hardware.
- Operational requirements.

## 16. Edge Cases and Failure Conditions

The implementations explicitly address several failure conditions.

| Failure condition | Handling |
|---|---|
| Invalid bounding-box dimensions | Reject input |
| Non-finite coordinates | Reject input |
| Invalid confidence | Reject prediction |
| Empty anchors | Reject configuration |
| Invalid regression values | Reject regression |
| Predictions outside image boundaries | Clip or discard |
| Overlapping duplicate detections | Apply NMS |
| Invalid segmentation dimensions | Reject masks |
| Invalid class identifiers | Reject masks |
| Empty foreground mask | Return zero instances |
| Repeated processing in a completed pipeline | Reject transition |
| Inference execution failure | Record failure state |
| Model not approved | Reject inference creation |
| Cross-project annotation | Reject database operation |
| Invalid run-state transition | Reject database update |

## 17. Limitations of the Demonstrations

The implementations demonstrate core algorithms and software architecture, not complete deep-learning frameworks.

The following capabilities are outside their scope:

- Neural-network training.
- Backpropagation.
- Gradient descent.
- Automatic differentiation.
- Actual convolutional backbone execution.
- GPU tensor operations.
- Pretrained model loading.
- Production image decoding.
- Full dataset augmentation.
- COCO-style mAP evaluation.
- Complete Mask R-CNN mask prediction.
- Production RoI Align.
- Learned segmentation boundaries.

The YOLO implementation demonstrates a simplified anchor-based prediction format.

Different YOLO versions use different output structures and decoding mechanisms.

The Faster R-CNN implementation uses externally supplied RPN objectness and regression values.

The segmentation implementation evaluates class-index masks and uses connected components for a simplified instance-separation example.

The PostgreSQL schema stores mask references and metadata rather than complete mask tensors.

These boundaries distinguish algorithmic demonstrations from full production inference systems.

## 18. Performance and Security Considerations

### Computational performance

- NMS has quadratic worst-case behavior in the number of candidate detections.
- Anchor generation scales with feature-map positions, scales, and aspect ratios.
- Connected-component analysis operates in linear time relative to mask pixels.
- Confusion-matrix construction operates in linear time relative to mask pixels.
- Sorting predictions adds an \(O(n\log n)\) processing stage.
- Large segmentation masks should be processed in memory-efficient batches.

### Data security

A production system should enforce:

- Authenticated model access.
- Role-based permissions.
- Dataset access restrictions.
- Encryption at rest and in transit.
- Image checksum verification.
- Model artifact integrity checks.
- Audit logging.
- Secure object-storage access.
- Retention policies.
- Controlled model approval.

Image storage keys should not expose credentials or sensitive storage paths.

Database access should use restricted roles and parameterized queries.

Model weights and image artifacts should be treated as untrusted external inputs until validated.

### Operational monitoring

A production computer vision service should monitor:

- Inference latency.
- GPU memory consumption.
- Detection confidence distributions.
- False-positive rates.
- False-negative rates.
- Segmentation mean IoU.
- Dataset drift.
- Model-version changes.
- Failed inference runs.
- Storage and processing costs.

Model quality should be evaluated on representative validation and test datasets rather than inferred from a small demonstration.

## 19. Execution Requirements

| Implementation | Runtime | External dependencies |
|---|---|---|
| Python | Python 3.10+ | None |
| JavaScript | Node.js 18+ | None |
| C++17 | C++17 compiler | None |
| Java | Java 17 | None |
| PostgreSQL | PostgreSQL 15+ | None |

The Python, JavaScript, C++, and Java programs contain executable demonstration scenarios.

The SQL script creates the relational schema, inserts sample records, executes database procedures, generates reports, and validates database integrity.

The programs implement the mathematical and processing components using deterministic inputs. They do not claim to produce predictions from actual image pixels without a neural-network inference backend.
