# Skellytracker ONNX Sidecar Specification

This document defines the JSON sidecar format used alongside exported ONNX models. A sidecar describes the **runtime contract** that Skellytracker (or any compatible consumer) needs to preprocess inputs, run inference, and interpret outputs.

Sidecars are **not** export logs. They must not contain training details, exporter flags, or descriptions of internal model architecture beyond what the host must do at inference time.

## File pairing and naming

Each deployable ONNX artifact, or precision-specific group of equivalent ONNX artifacts, is shipped with an adjacent sidecar:

| Artifact | Example |
|----------|---------|
| ONNX model | `yolo26-nano_b2_fp16.onnx` |
| Sidecar JSON | `yolo26-nano_b2_fp16.json` |
| Precision-grouped ONNX models | `yolo26-nano_b2_fp32.onnx`, `yolo26-nano_b2_fp16.onnx` |
| Precision-grouped sidecar JSON | `yolo26-nano_b2.json` |

Rules:

- For single-artifact sidecars, the sidecar filename is `{model_id}.json`, where `model_id` matches the ONNX stem.
- For precision-grouped sidecars, the sidecar filename uses the shared artifact stem without the trailing precision suffix. For example, `yolo26-nano_b2.json` may describe `yolo26-nano_b2_fp32.onnx`, `yolo26-nano_b2_fp16.onnx`, and `yolo26-nano_b2_int8.onnx`.
- YOLO-Exporter may also emit single-artifact sidecars during export, where `{model_id}.json` sits beside one precision-specific ONNX file such as `yolo26-nano_b2_fp16.onnx`. The runtime contract is the same; only the `onnx` reference shape differs.
- Use stable, human-readable `model_id` values (for example `yolo26-nano`, not `yolo26n`).
- One sidecar describes either one ONNX file referenced in `onnx.filename`, or one precision-equivalent set of ONNX files referenced in `onnx.precision_artifacts`.
- Optional derivative ONNX files (for example `*.preprocess_fp32.onnx`) do not get sidecars unless they define a separate runtime contract.

## Schema versioning

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `schema_version` | integer | yes | Sidecar schema version. Current version is `1`. Consumers must reject unknown versions they do not support. |

Because this schema has not shipped yet, schema version `1` includes both single-artifact sidecars and precision-grouped sidecars. After schema version `1` is released, breaking changes must increment `schema_version` and document the migration path in this file.

## Top-level structure

```json
{
  "schema_version": 1,
  "model_id": "yolo26-nano",
  "display_name": "YOLO26 Nano",
  "family": "yolo26",
  "role": "detector",
  "onnx": { },
  "input": { },
  "batching": { },
  "outputs": [ ],
  "postprocessing": { },
  "pose": { },
  "overlay": { }
}
```

### Model identity

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `model_id` | string | yes | Stable identifier used in filenames and configuration. |
| `display_name` | string | yes | Human-readable label for UI and logs. Do not include batch size, precision, or other variant suffixes; those belong in `model_id`, filenames, and `batching`. |
| `family` | string | yes | Model family namespace (for example `yolo26`, `yolov8`). Used to group related variants. |
| `role` | string | yes | High-level task role. Supported values are `"detector"` and `"pose_estimator"`. |

### ONNX reference

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `onnx.filename` | string | conditional | Basename of the ONNX file this sidecar describes. Required for single-artifact sidecars. |
| `onnx.sha256` | string | conditional | Lowercase hex SHA-256 of the ONNX file bytes. Required for single-artifact sidecars. |
| `onnx.precision_artifacts` | object | conditional | Map of available precision names to artifact descriptors. Required for precision-grouped sidecars. Keys should use lowercase names such as `"fp32"`, `"fp16"`, and `"int8"`. At least one precision artifact is required; no specific precision key is mandatory. |
| `onnx.precision_artifacts.*.filename` | string | yes | Basename of the ONNX file for this precision. |
| `onnx.precision_artifacts.*.sha256` | string | yes | Lowercase hex SHA-256 of this precision artifact's ONNX bytes. |
| `onnx.precision_artifacts.*.input_dtype` | string | no | Input dtype for this precision artifact when it differs across precision variants. |

For precision-grouped sidecars, `batching.batch_size` must match `input.shape[batch_axis]` and every fixed output batch dimension in `outputs[].shape`.

Precision availability describes which ONNX artifacts exist for a model. It does not guarantee that every execution provider or hardware target can use every listed precision. Consumers must validate the requested model, execution provider, hardware family, and available precision artifacts together before session creation.

## Input contract (`input`)

Describes what the host must feed into the ONNX graph before inference.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | string | yes | ONNX input tensor name. |
| `dtype` | string | conditional | Element type (for example `"float32"`, `"uint8"`). Required when all artifacts use the same input dtype. |
| `dtype_by_precision` | object | conditional | Map of precision name to input dtype. Required when a precision-grouped sidecar contains artifacts with different input dtypes. |
| `shape` | array | yes | Tensor shape. Each element is an integer or a symbolic axis name string. |
| `layout` | string | yes | Memory layout of image data. Use `"NCHW"` for batch × channels × height × width. |
| `dynamic_axes` | object | yes | Map of axis index strings to symbolic names for dynamic dimensions. Use `{}` when all axes are fixed. |
| `color_format` | string | yes | Channel order after host preprocessing. Use `"RGB"`. |
| `normalization` | object | yes | Host-side normalization applied before inference. |
| `normalization.scale` | number | yes | Per-channel scale factor (or scalar applied uniformly). |
| `normalization.mean` | array[number] | yes | Per-channel mean subtracted after scaling. Length 3 for RGB. |
| `normalization.std` | array[number] | yes | Per-channel divisor after mean subtraction. Length 3 for RGB. |
| `resize` | object | yes | Host-side resize behavior before tensor layout conversion. |
| `resize.method` | string | yes | Resize strategy. Use `"letterbox"` for aspect-ratio-preserving pad/scale. |
| `resize.target_size` | array[integer, integer] | yes | `[height, width]` inference resolution. |
| `resize.preserve_aspect_ratio` | boolean | yes | Whether letterbox scaling preserves aspect ratio. |
| `resize.pad_value` | number | yes | Fill value for letterbox padding (typically `114` for YOLO). |
| `coordinate_origin` | string | yes | Pixel coordinate origin for box decoding. Use `"top_left"`. |

Normalization semantics:

```text
normalized[c] = (input[c] * scale - mean[c]) / std[c]
```

For YOLO-style `/255` normalization into `[0, 1]`:

```json
"normalization": {
  "scale": 0.00392156862745098,
  "mean": [0.0, 0.0, 0.0],
  "std": [1.0, 1.0, 1.0]
}
```

When both `onnx.precision_artifacts.*.input_dtype` and `input.dtype_by_precision` are present, they must contain the same precision keys and matching dtype values.

For catalog display, consumers may derive a model's public `input_size` from `input.resize.target_size`. When both `input.resize.target_size` and fixed spatial dimensions in `input.shape` are present, they must describe the same height and width.

## Batching (`batching`)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `batch_axis` | integer | yes | Index of the batch dimension in input/output tensors. Typically `0`. |
| `supports_dynamic_batch` | boolean | yes | Whether the ONNX graph accepts variable batch size at runtime. |
| `batch_size` | integer | conditional | Fixed batch size. Required when `supports_dynamic_batch` is `false`; omit when the batch axis is dynamic. |
| `batch_conversion` | object | no | Declarative conversion profile for generating derivative fixed-batch ONNX artifacts before session creation. Present only when the fixed-batch source artifact is known to support conversion. |

When `supports_dynamic_batch` is `false` and `batch_conversion` is absent, consumers must pad or batch inputs to the fixed batch size declared in `input.shape[batch_axis]`.

When `supports_dynamic_batch` is `false` and `batch_conversion` is present, consumers may generate a derivative fixed-batch ONNX artifact for the requested runtime batch size before session creation. The generated artifact does not need its own sidecar when it preserves the same runtime contract except for batch dimension. Consumers must validate the generated ONNX input and output batch dimensions before using it.

Skellytracker does not impose a hard schema-level maximum realtime batch size. Implementations should reject non-positive batch sizes before conversion and report provider memory, conversion, session creation, warmup, or inference failures as recoverable runtime errors.

### Startup batch conversion (`batching.batch_conversion`)

`batch_conversion` is intentionally declarative. It names a converter profile and the graph facts a compatible converter needs, but it does not embed executable logic. Consumers should support known `profile_id` and `rewrite_rules` values explicitly.

The reference implementation in this repository is [`model_batch_convert`](../model_batch_converter/converter.py). It accepts either a full sidecar dict (`sidecar["batching"]["batch_conversion"]`) or a bare conversion profile. YOLO26 exports in this specification use static batch `2` as the conversion source; consumers derive fixed-batch artifacts for the requested runtime batch size before session creation.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `batch_conversion.profile_id` | string | yes | Stable converter profile identifier. For YOLO26 exports, derive as `"{family}-{role}-static-batch"` (for example `"yolo26-detector-static-batch"` or `"yolo26-pose-pose_estimator-static-batch"`). |
| `batch_conversion.source_batch_size` | integer | yes | Native fixed batch size of the source ONNX artifact. Must equal `batching.batch_size`, `input.shape[batch_axis]`, and fixed output batch dimensions. Must be greater than `1` for YOLO26 startup conversion. |
| `batch_conversion.target_batch.minimum` | integer | yes | Smallest target batch size accepted by the converter. Use `1` for YOLO26. |
| `batch_conversion.target_batch.axis` | integer | yes | Batch axis rewritten by the converter. Use `0` for YOLO26. |
| `batch_conversion.rewrite_rules` | array[string] | yes | Ordered set of named rewrite operations required by this profile. YOLO26 profiles list all four rules below. |
| `batch_conversion.tensor_matchers` | object | yes | Declarative descriptions of tensor patterns that batch conversion rewrites. |
| `batch_conversion.target_batch_one` | object | conditional | Required for YOLO26 profiles. Describes the topology rewrite needed when converting to batch `1`. |
| `batch_conversion.validation.input_shape` | array | yes | Expected generated input shape, using `"target_batch"` as a placeholder. |
| `batch_conversion.validation.output_shapes` | array[array] | yes | Expected generated output shapes, using `"target_batch"` as a placeholder. |

#### Supported YOLO26 `rewrite_rules`

| Rule | Description |
|------|-------------|
| `"metadata_batch"` | Rewrite ONNX metadata fields such as `batch` and `args["batch"]`. |
| `"leading_value_info_batch"` | Rewrite fixed leading batch dimensions in graph inputs, outputs, and intermediate `value_info` entries. When a dimension equals `source_batch_size`, replace it with the target batch. When a dimension is greater than `source_batch_size` and divisible by it, scale it proportionally (for example `600` becomes `300` when converting batch `2` to batch `1`). |
| `"int64_shape_first_dim"` | Rewrite 1-D int64 shape tensors whose first element equals the source batch. Single-value int64 tensors must not be treated as shapes because they are often axes. |
| `"batch_offset_initializer"` | Rewrite per-batch offset tensors shaped `[source_batch, 1]` with values `[[0], [stride]]` for a batch-2 source graph (for example `[[0], [300]]`). |

#### `tensor_matchers`

`tensor_matchers` documents the tensor patterns associated with the `int64_shape_first_dim` and `batch_offset_initializer` rewrite rules. Sidecar authors should populate the full matcher objects shown in the reference examples below. The reference converter reads `int64_shape_first_dim.minimum_size` (default `2`) and `batch_offset_initializer.stride` (optional stride validation).

`tensor_matchers.int64_shape_first_dim`:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `dtype` | string | yes | Element type. Use `"int64"`. |
| `rank` | integer | yes | Tensor rank. Use `1`. |
| `minimum_size` | integer | yes | Minimum number of elements required before treating a 1-D int64 tensor as a shape vector. Use `2`. |
| `first_value` | string | yes | Sentinel for the leading batch dimension. Use `"source_batch"`. |
| `rewrite_first_value_to` | string | yes | Sentinel for the rewritten batch dimension. Use `"target_batch"`. |

`tensor_matchers.batch_offset_initializer`:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `dtype` | string | yes | Element type. Use `"int64"`. |
| `shape` | array | yes | Source tensor shape before conversion. Use `["source_batch", 1]`. |
| `start` | integer | yes | Expected first offset value. Use `0`. |
| `stride` | integer | yes | Spacing between per-batch offsets. For YOLO26, this equals the fixed instance-cap dimension from the primary output shape (for example `300` when outputs are shaped `[batch, 300, 6]` or `[batch, 300, 57]`). |
| `rewrite_shape` | array | yes | Target tensor shape after conversion. Use `["target_batch", 1]`. |

#### `target_batch_one`

For YOLO26 detector and pose exports, converting to batch `1` removes an extra batch-offset `Add` node. `target_batch_one` names the offset initializer that identifies this node and tells the converter how to rewire the graph. The offset initializer name is role-specific:

| Role | `offset_initializer_name` |
|------|---------------------------|
| `detector` | `/model.23/Mul_3_output_0` |
| `pose_estimator` | `/model.23/Mul_4_output_0` |

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `remove_batch_offset_add` | boolean | yes | When `true`, remove the batch-offset `Add` node during conversion to batch `1`. |
| `offset_initializer_name` | string | yes | Name of the `[source_batch, 1]` offset initializer wired into the `Add` node. |
| `rewire_producer_output` | boolean | yes | When `true`, replace the producer output that fed the `Add` node with the `Add` output name. Converters must update the matching output slot on multi-output producers (for example `TopK`) rather than assuming a single-output tensor rename. |
| `rewire_consumers` | boolean | yes | When `true`, replace downstream consumer inputs that referenced the pre-`Add` tensor with the `Add` output name. |

Detector example:

```json
"target_batch_one": {
  "remove_batch_offset_add": true,
  "offset_initializer_name": "/model.23/Mul_3_output_0",
  "rewire_producer_output": true,
  "rewire_consumers": true
}
```

Pose example:

```json
"target_batch_one": {
  "remove_batch_offset_add": true,
  "offset_initializer_name": "/model.23/Mul_4_output_0",
  "rewire_producer_output": true,
  "rewire_consumers": true
}
```

#### Reference converter behavior (`model_batch_convert`)

The reference converter enforces these runtime checks before rewriting the graph:

1. `profile_id` is present.
2. `target_batch` is greater than or equal to `target_batch.minimum`.
3. The source ONNX graph has exactly one input with a static leading batch dimension greater than `1`.
4. That batch dimension equals `source_batch_size`.
5. After rewriting, generated input and output shapes match `validation.input_shape` and `validation.output_shapes`, substituting `"target_batch"` with the requested target batch.

Rewrite order for YOLO26 profiles:

1. Apply `metadata_batch`.
2. When `target_batch` is `1`, apply the `target_batch_one` topology rewrite.
3. Apply `leading_value_info_batch` to graph inputs, `value_info`, and outputs.
4. Apply `int64_shape_first_dim` and `batch_offset_initializer` to int64 initializers and constant tensor attributes.
5. Validate shapes, then run `onnx.checker.check_model` on the generated artifact.

Generated derivative ONNX files do not need their own sidecar when they preserve the same runtime contract except for batch dimension.

## Output contract (`outputs`)

`outputs` is an array of one or more output tensor descriptors. Detection models typically expose a single detections tensor. Pose estimators may expose keypoints directly, or may expose separate coordinate, score, visibility, and bounding-box tensors.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | string | yes | ONNX output tensor name. |
| `dtype` | string | yes | Element type. |
| `shape` | array | yes | Output tensor shape. |
| `rank` | integer | yes | Number of dimensions in `shape`. |
| `semantic` | string | yes | Meaning of the tensor. Use `"detections"`, `"keypoints"`, `"keypoint_scores"`, `"keypoint_visibility"`, `"poses"`, or another documented value. |
| `fields` | array[string] | conditional | Ordered field names for the last dimension when rows are packed. Required for `"detections"` and packed `"poses"` outputs. |
| `box_format` | string | conditional | Bounding-box encoding. Required for detection outputs. Use `"xyxy"` or `"xywh"`. |
| `coordinate_space` | string | conditional | Reference frame for box coordinates. Use `"letterboxed_input"` when boxes are in inference-resolution letterboxed space. |
| `requires_nms` | boolean | yes | Whether Skellytracker must run NMS on this output before use. |
| `class_id_base` | integer | yes | Origin of class IDs (`0` for zero-based COCO-style labels). |
| `person_class_id` | integer | yes | Class ID for the person category in this model's label map. |
| `score_field` | string | yes | Name of the confidence field within `fields`. |
| `class_field` | string or null | conditional | Name of the class ID field within `fields`. Use `null` when the output contains only person boxes and has no class field. |
| `max_detections` | integer or null | yes | Maximum number of detections per batch item when output shape is fixed. Use `null` for packed pose rows where the instance cap is only expressed in `shape`. |
| `may_include_non_person_classes` | boolean | yes | Whether non-person classes may appear and require filtering. |

### Detection row layout

When `semantic` is `"detections"`, the last dimension of the output tensor is a fixed-width row of scalar fields listed in `fields`.

Example row order for YOLO26 end-to-end exports:

```json
"fields": ["x1", "y1", "x2", "y2", "score", "class_id"]
```

Consumers must use `fields` order rather than assuming a family-specific layout.

### Pose output layouts

Pose outputs must make keypoint layout explicit. Use one of these common semantic forms:

| Semantic | Typical shape | Description |
|----------|---------------|-------------|
| `"keypoints"` | `[batch, instances, keypoints, 2]` or `[batch, keypoints, 2]` | Keypoint x/y coordinates. |
| `"keypoint_scores"` | `[batch, instances, keypoints]` or `[batch, keypoints]` | Confidence score for each keypoint. |
| `"keypoint_visibility"` | `[batch, instances, keypoints]` or `[batch, keypoints]` | Visibility flag or probability, if distinct from score. |
| `"poses"` | `[batch, instances, keypoints, fields]` or `[batch, keypoints, fields]` | Packed keypoint rows, typically `["x", "y", "score"]` or `["x", "y", "score", "visibility"]`. |

Pose output descriptors should also include these fields:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `keypoint_axis` | integer | yes | Axis index containing keypoints. |
| `keypoint_count` | integer | yes | Number of keypoints predicted for each person. |
| `coordinate_space` | string | yes | Coordinate frame for keypoints: `"letterboxed_input"`, `"source_image"`, or `"person_crop"`. |
| `fields` | array[string] | conditional | Required for packed `"poses"` tensors. |
| `keypoint_format` | object | conditional | Required when keypoints are flattened inside a packed row instead of represented by a dedicated keypoint axis. |

For flattened packed rows, use `keypoint_format`:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `keypoint_format.storage` | string | yes | Use `"flattened"` for keypoints embedded in a row vector. |
| `keypoint_format.start_index` | integer | yes | Index in the final row dimension where keypoint data begins. |
| `keypoint_format.fields` | array[string] | yes | Per-keypoint field order, usually `["x", "y", "score"]`. |
| `keypoint_format.stride` | integer | yes | Number of scalar values per keypoint. |

## Pose estimator contract (`pose`)

Required when `role` is `"pose_estimator"`.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `estimator_type` | string | yes | `"one_stage_multi_person"` for full-image multi-person models like RTMO, or `"top_down_single_person"` for crop-based models like RTMW. |
| `requires_detector` | boolean | yes | Whether Skellytracker must run a detector before this model. |
| `detector` | object or null | yes | Detector requirements. Use `null` when `requires_detector` is `false`. |
| `input_source` | string | yes | `"source_image"` for full-frame models, `"person_crop"` for top-down pose models. |
| `instances_per_input` | string | yes | `"multiple"` for multi-person full-frame outputs, `"single"` for one person per crop. |
| `keypoint_schema` | string | yes | Keypoint convention, such as `"coco_17"` or `"coco_wholebody_133"`. |
| `keypoint_count` | integer | yes | Number of keypoints predicted per person. |
| `keypoint_labels` | array[string] | yes | Ordered labels for the keypoint axis. Length must equal `keypoint_count`. |
| `keypoint_score_default_threshold` | number | yes | Default score threshold for drawing or accepting a keypoint. |
| `bbox_required_for_output_mapping` | boolean | yes | Whether the host needs the source detection/crop box to map output coordinates back to the source image. |

### Detector dependency

`requires_detector` describes host orchestration, not model internals.

When `requires_detector` is `false`, the pose model consumes the source image (after its own preprocessing) and returns one or more people directly. RTMO is this style.

When `requires_detector` is `true`, the pose model consumes a person crop produced from a detector. The sidecar must include `pose.detector`:

```json
"detector": {
  "required_role": "detector",
  "target_class_id": 0,
  "bbox_format": "xyxy",
  "bbox_coordinate_space": "source_image",
  "crop_policy": {
    "source": "detector_box",
    "expand_ratio": 1.25,
    "maintain_aspect_ratio": true
  },
  "compatible_model_families": ["yolo26"]
}
```

RTMW is this style: Skellytracker should run a person detector first, crop each detected person, run RTMW on each crop, then map keypoints back to the source image.

## Overlay contract (`overlay`)

Required when `role` is `"pose_estimator"`. This section tells Skellytracker how to draw keypoints and skeletons without hard-coded family logic.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `draw_keypoints` | boolean | yes | Whether keypoints should be drawn by default. |
| `draw_skeleton` | boolean | yes | Whether skeleton edges/contours should be drawn by default. |
| `keypoint_radius` | integer | yes | Default point radius in pixels. |
| `line_width` | integer | yes | Default skeleton line width in pixels. |
| `score_threshold` | number | yes | Minimum keypoint score for drawing. |
| `color_format` | string | yes | Color encoding used by this section. Use `"hex_rgb"` for `"#RRGGBB"` strings. |
| `palette` | object | yes | Named standard colors available to groups and skeleton entries. |
| `groups` | object | yes | Named keypoint groups with labels and standard colors. |
| `skeleton` | array[object] | yes | Edges or contours to draw. |
| `label_style` | object | no | Optional text-label rendering settings. |

Recommended standard palette:

```json
"color_format": "hex_rgb",
"palette": {
  "body": "#00B7EB",
  "left": "#00C853",
  "right": "#FF5252",
  "feet": "#FFC107",
  "face": "#E040FB",
  "left_hand": "#64DD17",
  "right_hand": "#FF6E40",
  "low_confidence": "#9E9E9E"
}
```

Group colors should reference this palette with a `color` field:

```json
"groups": {
  "body": { "labels": "coco_17", "color": "body" },
  "left_hand": { "labels": "left_hand_root..left_pinky_4", "color": "left_hand" }
}
```

Skeleton entries inherit their group's color unless they define `color`. The `color` value may be either a palette key (for example `"left"`) or a literal `"#RRGGBB"` string. For mirrored body limbs, use `"left"` and `"right"` so overlays consistently distinguish the person's left and right sides.

For large schemas, `groups.*.labels` and contour `labels` may be explicit arrays, preset names defined in this specification (for example `"coco_17"`), or range strings in the form `"prefix_start..prefix_end"` when the prefix and numeric suffix match labels in `pose.keypoint_labels` (for example `"face_0..face_16"`). Consumers must expand ranges in ascending numeric order.

Each `skeleton` entry is either an edge:

```json
{ "type": "edge", "from": "left_shoulder", "to": "left_elbow", "group": "body", "color": "left" }
```

or a contour:

```json
{
  "type": "contour",
  "labels": ["face_0", "face_1", "face_2"],
  "closed": false,
  "group": "face",
  "color": "face"
}
```

Consumers should skip drawing an edge if either endpoint is below `overlay.score_threshold`.

The skeleton array may also use a named preset when the preset is defined by this specification:

```json
{ "type": "preset", "name": "coco_17_body", "group": "body", "color": "body" }
```

Hand skeleton shorthand is allowed for COCO-WholeBody hands:

```json
{ "type": "hand", "root": "left_hand_root", "group": "left_hand" }
```

It expands to root-to-thumb/index/middle/ring/pinky chains for the matching hand prefix.

### `requires_nms` semantics

`requires_nms` is an **action flag for the host**, not a description of internal model processing.

| Value | Host behavior |
|-------|---------------|
| `false` | Output rows are ready for thresholding, class filtering, and coordinate remapping. Do not run NMS. |
| `true` | Output requires host-side NMS before downstream use. |

The same value should appear on the relevant output descriptor and in `postprocessing.requires_nms`.

Do **not** use implementation-specific labels such as `nms_included_in_model`, `post_nms_detections`, or `end2end_topk_detections`.

## Postprocessing (`postprocessing`)

Runtime actions Skellytracker applies after inference.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `requires_nms` | boolean | yes | Must match the primary detection output's `requires_nms`. |
| `filter_class_id` | integer | conditional | Default class ID to retain (for person-only pipelines, typically `0`). Required for detector sidecars; omit for one-stage pose estimators that do not expose a class filter step. |
| `confidence_threshold_default` | number | yes | Default score threshold in `[0, 1]`. |
| `map_boxes_to_source_image` | boolean | yes | Whether boxes in `coordinate_space: "letterboxed_input"` must be inverse-mapped to the original image. |
| `map_keypoints_to_source_image` | boolean | conditional | Whether keypoints in `coordinate_space: "letterboxed_input"` must be inverse-mapped to the original image. Required for full-frame pose estimators such as YOLO26 pose and RTMO. |

## Consumer workflow

```mermaid
flowchart LR
  sourceImage[SourceImage] --> roleCheck{role}
  roleCheck -->|detector| detPreprocess[DetectorPreprocess]
  detPreprocess --> detInfer[DetectorInference]
  detInfer --> maybeNms{requires_nms?}
  maybeNms -->|true| nms[RunNMS]
  maybeNms -->|false| detFilter[ThresholdAndFilter]
  nms --> detFilter
  detFilter --> detections[Detections]
  roleCheck -->|pose_estimator| poseNeedsDetector{requires_detector?}
  poseNeedsDetector -->|false| posePreprocess[PosePreprocessFullImage]
  poseNeedsDetector -->|true| cropPeople[DetectorBoxesToPersonCrops]
  cropPeople --> posePreprocess
  posePreprocess --> poseInfer[PoseInference]
  poseInfer --> mapPose[MapKeypointsToSourceImage]
  mapPose --> overlay[DrawOverlay]
```

Recommended load sequence:

1. Read sidecar JSON and verify `schema_version`.
2. Select the ONNX artifact. For single-artifact sidecars, use `onnx.filename`; for precision-grouped sidecars, choose an entry from `onnx.precision_artifacts` using the runtime precision policy.
3. Verify the selected ONNX file exists and its `sha256` matches.
4. If startup batch conversion is requested, generate or reuse a converted fixed-batch ONNX artifact and validate its input/output batch dimensions.
5. Validate ONNX input/output names, shapes, and dtypes against the sidecar and selected precision.
6. Configure preprocessing from `input` and `batching`.
7. Branch on `role`.
8. For detectors, branch on `postprocessing.requires_nms`, then apply class filtering, confidence threshold, and box remapping.
9. For pose estimators, check `pose.requires_detector`, run any required detector/crop step, then map keypoints back to the source image and draw using `overlay`.

## Standard keypoint label sets

### COCO-17 labels

Used by RTMO body pose models.

```json
[
  "nose",
  "left_eye",
  "right_eye",
  "left_ear",
  "right_ear",
  "left_shoulder",
  "right_shoulder",
  "left_elbow",
  "right_elbow",
  "left_wrist",
  "right_wrist",
  "left_hip",
  "right_hip",
  "left_knee",
  "right_knee",
  "left_ankle",
  "right_ankle"
]
```

Recommended COCO-17 overlay skeleton:

```json
[
  ["left_ankle", "left_knee"],
  ["left_knee", "left_hip"],
  ["right_ankle", "right_knee"],
  ["right_knee", "right_hip"],
  ["left_hip", "right_hip"],
  ["left_shoulder", "left_hip"],
  ["right_shoulder", "right_hip"],
  ["left_shoulder", "right_shoulder"],
  ["left_shoulder", "left_elbow"],
  ["right_shoulder", "right_elbow"],
  ["left_elbow", "left_wrist"],
  ["right_elbow", "right_wrist"],
  ["left_eye", "right_eye"],
  ["nose", "left_eye"],
  ["nose", "right_eye"],
  ["left_eye", "left_ear"],
  ["right_eye", "right_ear"],
  ["left_ear", "left_shoulder"],
  ["right_ear", "right_shoulder"]
]
```

### COCO-WholeBody-133 labels

Used by RTMW whole-body pose models. The ordering is body (17), feet (6), face (68), left hand (21), and right hand (21).

```json
[
  "nose",
  "left_eye",
  "right_eye",
  "left_ear",
  "right_ear",
  "left_shoulder",
  "right_shoulder",
  "left_elbow",
  "right_elbow",
  "left_wrist",
  "right_wrist",
  "left_hip",
  "right_hip",
  "left_knee",
  "right_knee",
  "left_ankle",
  "right_ankle",
  "left_big_toe",
  "left_small_toe",
  "left_heel",
  "right_big_toe",
  "right_small_toe",
  "right_heel",
  "face_0",
  "face_1",
  "face_2",
  "face_3",
  "face_4",
  "face_5",
  "face_6",
  "face_7",
  "face_8",
  "face_9",
  "face_10",
  "face_11",
  "face_12",
  "face_13",
  "face_14",
  "face_15",
  "face_16",
  "face_17",
  "face_18",
  "face_19",
  "face_20",
  "face_21",
  "face_22",
  "face_23",
  "face_24",
  "face_25",
  "face_26",
  "face_27",
  "face_28",
  "face_29",
  "face_30",
  "face_31",
  "face_32",
  "face_33",
  "face_34",
  "face_35",
  "face_36",
  "face_37",
  "face_38",
  "face_39",
  "face_40",
  "face_41",
  "face_42",
  "face_43",
  "face_44",
  "face_45",
  "face_46",
  "face_47",
  "face_48",
  "face_49",
  "face_50",
  "face_51",
  "face_52",
  "face_53",
  "face_54",
  "face_55",
  "face_56",
  "face_57",
  "face_58",
  "face_59",
  "face_60",
  "face_61",
  "face_62",
  "face_63",
  "face_64",
  "face_65",
  "face_66",
  "face_67",
  "left_hand_root",
  "left_thumb_1",
  "left_thumb_2",
  "left_thumb_3",
  "left_thumb_4",
  "left_index_1",
  "left_index_2",
  "left_index_3",
  "left_index_4",
  "left_middle_1",
  "left_middle_2",
  "left_middle_3",
  "left_middle_4",
  "left_ring_1",
  "left_ring_2",
  "left_ring_3",
  "left_ring_4",
  "left_pinky_1",
  "left_pinky_2",
  "left_pinky_3",
  "left_pinky_4",
  "right_hand_root",
  "right_thumb_1",
  "right_thumb_2",
  "right_thumb_3",
  "right_thumb_4",
  "right_index_1",
  "right_index_2",
  "right_index_3",
  "right_index_4",
  "right_middle_1",
  "right_middle_2",
  "right_middle_3",
  "right_middle_4",
  "right_ring_1",
  "right_ring_2",
  "right_ring_3",
  "right_ring_4",
  "right_pinky_1",
  "right_pinky_2",
  "right_pinky_3",
  "right_pinky_4"
]
```

Recommended COCO-WholeBody overlay:

- Draw the COCO-17 body skeleton above.
- Draw foot edges: `left_ankle` to `left_big_toe`, `left_big_toe` to `left_small_toe`, `left_ankle` to `left_heel`, `right_ankle` to `right_big_toe`, `right_big_toe` to `right_small_toe`, `right_ankle` to `right_heel`.
- Draw hand chains from each hand root to thumb, index, middle, ring, and pinky tips.
- Draw face contours using ordered `face_*` labels: jaw `face_0..face_16`, left eyebrow `face_17..face_21`, right eyebrow `face_22..face_26`, nose bridge `face_27..face_30`, nose lower `face_31..face_35`, left eye `face_36..face_41`, right eye `face_42..face_47`, outer mouth `face_48..face_59`, inner mouth `face_60..face_67`.

## Reference example: YOLO26 Nano detector with precision artifacts

YOLO26 detector examples in this specification use static batch `2`.

```json
{
  "schema_version": 1,
  "model_id": "yolo26-nano",
  "display_name": "YOLO26 Nano",
  "family": "yolo26",
  "role": "detector",
  "onnx": {
    "precision_artifacts": {
      "fp32": {
        "filename": "yolo26-nano_b2_fp32.onnx",
        "sha256": "<lowercase-hex-sha256>",
        "input_dtype": "float32"
      },
      "fp16": {
        "filename": "yolo26-nano_b2_fp16.onnx",
        "sha256": "<lowercase-hex-sha256>",
        "input_dtype": "float16"
      },
      "int8": {
        "filename": "yolo26-nano_b2_int8.onnx",
        "sha256": "<lowercase-hex-sha256>",
        "input_dtype": "uint8"
      }
    }
  },
  "input": {
    "name": "images",
    "dtype_by_precision": {
      "fp32": "float32",
      "fp16": "float16",
      "int8": "uint8"
    },
    "shape": [2, 3, 640, 640],
    "layout": "NCHW",
    "dynamic_axes": {},
    "color_format": "RGB",
    "normalization": {
      "scale": 0.00392156862745098,
      "mean": [0.0, 0.0, 0.0],
      "std": [1.0, 1.0, 1.0]
    },
    "resize": {
      "method": "letterbox",
      "target_size": [640, 640],
      "preserve_aspect_ratio": true,
      "pad_value": 114
    },
    "coordinate_origin": "top_left"
  },
  "batching": {
    "batch_axis": 0,
    "supports_dynamic_batch": false,
    "batch_size": 2,
    "batch_conversion": {
      "profile_id": "yolo26-detector-static-batch",
      "source_batch_size": 2,
      "target_batch": {
        "minimum": 1,
        "axis": 0
      },
      "rewrite_rules": [
        "metadata_batch",
        "leading_value_info_batch",
        "int64_shape_first_dim",
        "batch_offset_initializer"
      ],
      "tensor_matchers": {
        "int64_shape_first_dim": {
          "dtype": "int64",
          "rank": 1,
          "minimum_size": 2,
          "first_value": "source_batch",
          "rewrite_first_value_to": "target_batch"
        },
        "batch_offset_initializer": {
          "dtype": "int64",
          "shape": ["source_batch", 1],
          "start": 0,
          "stride": 300,
          "rewrite_shape": ["target_batch", 1]
        }
      },
      "target_batch_one": {
        "remove_batch_offset_add": true,
        "offset_initializer_name": "/model.23/Mul_3_output_0",
        "rewire_producer_output": true,
        "rewire_consumers": true
      },
      "validation": {
        "input_shape": ["target_batch", 3, 640, 640],
        "output_shapes": [["target_batch", 300, 6]]
      }
    }
  },
  "outputs": [
    {
      "name": "output0",
      "dtype": "float32",
      "shape": [2, 300, 6],
      "rank": 3,
      "semantic": "detections",
      "fields": ["x1", "y1", "x2", "y2", "score", "class_id"],
      "box_format": "xyxy",
      "coordinate_space": "letterboxed_input",
      "requires_nms": false,
      "class_id_base": 0,
      "person_class_id": 0,
      "score_field": "score",
      "class_field": "class_id",
      "max_detections": 300,
      "may_include_non_person_classes": true
    }
  ],
  "postprocessing": {
    "requires_nms": false,
    "filter_class_id": 0,
    "confidence_threshold_default": 0.7,
    "map_boxes_to_source_image": true
  }
}
```

## Reference example: RTMO body pose estimator

RTMO is a one-stage multi-person body pose estimator. It consumes the full source image and does **not** require a separate detector.

```json
{
  "schema_version": 1,
  "model_id": "rtmo-l-coco",
  "display_name": "RTMO L COCO",
  "family": "rtmo",
  "role": "pose_estimator",
  "onnx": {
    "filename": "rtmo-l-coco.onnx",
    "sha256": "<lowercase-hex-sha256>"
  },
  "input": {
    "name": "input",
    "dtype": "float32",
    "shape": [1, 3, 640, 640],
    "layout": "NCHW",
    "dynamic_axes": {},
    "color_format": "RGB",
    "normalization": {
      "scale": 1.0,
      "mean": [123.675, 116.28, 103.53],
      "std": [58.395, 57.12, 57.375]
    },
    "resize": {
      "method": "letterbox",
      "target_size": [640, 640],
      "preserve_aspect_ratio": true,
      "pad_value": 114
    },
    "coordinate_origin": "top_left"
  },
  "batching": {
    "batch_axis": 0,
    "supports_dynamic_batch": false,
    "batch_size": 1
  },
  "outputs": [
    {
      "name": "poses",
      "dtype": "float32",
      "shape": [1, "max_instances", 17, 3],
      "rank": 4,
      "semantic": "poses",
      "fields": ["x", "y", "score"],
      "keypoint_axis": 2,
      "keypoint_count": 17,
      "coordinate_space": "letterboxed_input"
    },
    {
      "name": "boxes",
      "dtype": "float32",
      "shape": [1, "max_instances", 5],
      "rank": 3,
      "semantic": "detections",
      "fields": ["x1", "y1", "x2", "y2", "score"],
      "box_format": "xyxy",
      "coordinate_space": "letterboxed_input",
      "requires_nms": false,
      "class_id_base": 0,
      "person_class_id": 0,
      "score_field": "score",
      "class_field": null,
      "max_detections": null,
      "may_include_non_person_classes": false
    }
  ],
  "pose": {
    "estimator_type": "one_stage_multi_person",
    "requires_detector": false,
    "detector": null,
    "input_source": "source_image",
    "instances_per_input": "multiple",
    "keypoint_schema": "coco_17",
    "keypoint_count": 17,
    "keypoint_labels": [
      "nose",
      "left_eye",
      "right_eye",
      "left_ear",
      "right_ear",
      "left_shoulder",
      "right_shoulder",
      "left_elbow",
      "right_elbow",
      "left_wrist",
      "right_wrist",
      "left_hip",
      "right_hip",
      "left_knee",
      "right_knee",
      "left_ankle",
      "right_ankle"
    ],
    "keypoint_score_default_threshold": 0.3,
    "bbox_required_for_output_mapping": false
  },
  "postprocessing": {
    "requires_nms": false,
    "confidence_threshold_default": 0.3,
    "map_boxes_to_source_image": true,
    "map_keypoints_to_source_image": true
  },
  "overlay": {
    "draw_keypoints": true,
    "draw_skeleton": true,
    "keypoint_radius": 3,
    "line_width": 2,
    "score_threshold": 0.3,
    "color_format": "hex_rgb",
    "palette": {
      "body": "#00B7EB",
      "left": "#00C853",
      "right": "#FF5252",
      "feet": "#FFC107",
      "face": "#E040FB",
      "left_hand": "#64DD17",
      "right_hand": "#FF6E40",
      "low_confidence": "#9E9E9E"
    },
    "groups": {
      "body": {
        "labels": [
          "nose",
          "left_eye",
          "right_eye",
          "left_ear",
          "right_ear",
          "left_shoulder",
          "right_shoulder",
          "left_elbow",
          "right_elbow",
          "left_wrist",
          "right_wrist",
          "left_hip",
          "right_hip",
          "left_knee",
          "right_knee",
          "left_ankle",
          "right_ankle"
        ],
        "color": "body"
      }
    },
    "skeleton": [
      { "type": "edge", "from": "left_ankle", "to": "left_knee", "group": "body", "color": "left" },
      { "type": "edge", "from": "left_knee", "to": "left_hip", "group": "body", "color": "left" },
      { "type": "edge", "from": "right_ankle", "to": "right_knee", "group": "body", "color": "right" },
      { "type": "edge", "from": "right_knee", "to": "right_hip", "group": "body", "color": "right" },
      { "type": "edge", "from": "left_hip", "to": "right_hip", "group": "body", "color": "body" },
      { "type": "edge", "from": "left_shoulder", "to": "left_hip", "group": "body", "color": "left" },
      { "type": "edge", "from": "right_shoulder", "to": "right_hip", "group": "body", "color": "right" },
      { "type": "edge", "from": "left_shoulder", "to": "right_shoulder", "group": "body", "color": "body" },
      { "type": "edge", "from": "left_shoulder", "to": "left_elbow", "group": "body", "color": "left" },
      { "type": "edge", "from": "right_shoulder", "to": "right_elbow", "group": "body", "color": "right" },
      { "type": "edge", "from": "left_elbow", "to": "left_wrist", "group": "body", "color": "left" },
      { "type": "edge", "from": "right_elbow", "to": "right_wrist", "group": "body", "color": "right" },
      { "type": "edge", "from": "left_eye", "to": "right_eye", "group": "body", "color": "body" },
      { "type": "edge", "from": "nose", "to": "left_eye", "group": "body", "color": "left" },
      { "type": "edge", "from": "nose", "to": "right_eye", "group": "body", "color": "right" },
      { "type": "edge", "from": "left_eye", "to": "left_ear", "group": "body", "color": "left" },
      { "type": "edge", "from": "right_eye", "to": "right_ear", "group": "body", "color": "right" },
      { "type": "edge", "from": "left_ear", "to": "left_shoulder", "group": "body", "color": "left" },
      { "type": "edge", "from": "right_ear", "to": "right_shoulder", "group": "body", "color": "right" }
    ]
  }
}
```

## Reference example: YOLO26 Pose Nano with precision artifacts

YOLO26 pose models are one-stage person detector plus pose estimators. They consume the full source image and do **not** require a separate detector. YOLO-Exporter examples use static batch `2`; when `batching.batch_conversion` is present, consumers may derive other fixed-batch artifacts before session creation. Packed pose exports commonly expose each person row as a box, score/class fields, and COCO-17 keypoints in a `[2, 300, 57]` tensor (`57 = 6 + 17 × 3`).

```json
{
  "schema_version": 1,
  "model_id": "yolo26-pose-nano",
  "display_name": "YOLO26 Pose Nano",
  "family": "yolo26-pose",
  "role": "pose_estimator",
  "onnx": {
    "precision_artifacts": {
      "fp32": {
        "filename": "yolo26-pose-nano_b2_fp32.onnx",
        "sha256": "<lowercase-hex-sha256>",
        "input_dtype": "float32"
      },
      "fp16": {
        "filename": "yolo26-pose-nano_b2_fp16.onnx",
        "sha256": "<lowercase-hex-sha256>",
        "input_dtype": "float16"
      },
      "int8": {
        "filename": "yolo26-pose-nano_b2_int8.onnx",
        "sha256": "<lowercase-hex-sha256>",
        "input_dtype": "uint8"
      }
    }
  },
  "input": {
    "name": "images",
    "dtype_by_precision": {
      "fp32": "float32",
      "fp16": "float16",
      "int8": "uint8"
    },
    "shape": [2, 3, 640, 640],
    "layout": "NCHW",
    "dynamic_axes": {},
    "color_format": "RGB",
    "normalization": {
      "scale": 0.00392156862745098,
      "mean": [0.0, 0.0, 0.0],
      "std": [1.0, 1.0, 1.0]
    },
    "resize": {
      "method": "letterbox",
      "target_size": [640, 640],
      "preserve_aspect_ratio": true,
      "pad_value": 114
    },
    "coordinate_origin": "top_left"
  },
  "batching": {
    "batch_axis": 0,
    "supports_dynamic_batch": false,
    "batch_size": 2,
    "batch_conversion": {
      "profile_id": "yolo26-pose-pose_estimator-static-batch",
      "source_batch_size": 2,
      "target_batch": {
        "minimum": 1,
        "axis": 0
      },
      "rewrite_rules": [
        "metadata_batch",
        "leading_value_info_batch",
        "int64_shape_first_dim",
        "batch_offset_initializer"
      ],
      "tensor_matchers": {
        "int64_shape_first_dim": {
          "dtype": "int64",
          "rank": 1,
          "minimum_size": 2,
          "first_value": "source_batch",
          "rewrite_first_value_to": "target_batch"
        },
        "batch_offset_initializer": {
          "dtype": "int64",
          "shape": ["source_batch", 1],
          "start": 0,
          "stride": 300,
          "rewrite_shape": ["target_batch", 1]
        }
      },
      "target_batch_one": {
        "remove_batch_offset_add": true,
        "offset_initializer_name": "/model.23/Mul_4_output_0",
        "rewire_producer_output": true,
        "rewire_consumers": true
      },
      "validation": {
        "input_shape": ["target_batch", 3, 640, 640],
        "output_shapes": [["target_batch", 300, 57]]
      }
    }
  },
  "outputs": [
    {
      "name": "output0",
      "dtype": "float32",
      "shape": [2, 300, 57],
      "rank": 3,
      "semantic": "poses",
      "fields": [
        "x1",
        "y1",
        "x2",
        "y2",
        "score",
        "class_id",
        "keypoints"
      ],
      "box_format": "xyxy",
      "coordinate_space": "letterboxed_input",
      "requires_nms": false,
      "class_id_base": 0,
      "person_class_id": 0,
      "score_field": "score",
      "class_field": "class_id",
      "max_detections": null,
      "may_include_non_person_classes": false,
      "keypoint_axis": 2,
      "keypoint_count": 17,
      "keypoint_format": {
        "storage": "flattened",
        "start_index": 6,
        "fields": ["x", "y", "score"],
        "stride": 3
      }
    }
  ],
  "pose": {
    "estimator_type": "one_stage_multi_person",
    "requires_detector": false,
    "detector": null,
    "input_source": "source_image",
    "instances_per_input": "multiple",
    "keypoint_schema": "coco_17",
    "keypoint_count": 17,
    "keypoint_labels": [
      "nose",
      "left_eye",
      "right_eye",
      "left_ear",
      "right_ear",
      "left_shoulder",
      "right_shoulder",
      "left_elbow",
      "right_elbow",
      "left_wrist",
      "right_wrist",
      "left_hip",
      "right_hip",
      "left_knee",
      "right_knee",
      "left_ankle",
      "right_ankle"
    ],
    "keypoint_score_default_threshold": 0.3,
    "bbox_required_for_output_mapping": false
  },
  "postprocessing": {
    "requires_nms": false,
    "confidence_threshold_default": 0.3,
    "map_boxes_to_source_image": true,
    "map_keypoints_to_source_image": true
  },
  "overlay": {
    "draw_keypoints": true,
    "draw_skeleton": true,
    "keypoint_radius": 3,
    "line_width": 2,
    "score_threshold": 0.3,
    "color_format": "hex_rgb",
    "palette": {
      "body": "#00B7EB",
      "left": "#00C853",
      "right": "#FF5252",
      "feet": "#FFC107",
      "face": "#E040FB",
      "left_hand": "#64DD17",
      "right_hand": "#FF6E40",
      "low_confidence": "#9E9E9E"
    },
    "groups": {
      "body": { "labels": "coco_17", "color": "body" }
    },
    "skeleton": [
      { "type": "preset", "name": "coco_17_body", "group": "body", "color": "body" }
    ]
  }
}
```

If the finalized YOLO26 pose ONNX exposes separate tensors for boxes, keypoints, and keypoint scores instead of one packed tensor, keep the same `pose` and `overlay` sections but split `outputs` into separate descriptors using `semantic: "detections"`, `semantic: "keypoints"`, and `semantic: "keypoint_scores"`.

## Reference example: RTMW whole-body pose estimator

RTMW is a top-down whole-body pose estimator. It requires a detector to produce person boxes, runs one person crop at a time, and estimates 133 COCO-WholeBody keypoints. The required `keypoint_labels` are the complete COCO-WholeBody-133 label array defined above.

```json
{
  "schema_version": 1,
  "model_id": "rtmw-l-coco-wholebody",
  "display_name": "RTMW L COCO-WholeBody",
  "family": "rtmw",
  "role": "pose_estimator",
  "onnx": {
    "filename": "rtmw-l-coco-wholebody.onnx",
    "sha256": "<lowercase-hex-sha256>"
  },
  "input": {
    "name": "input",
    "dtype": "float32",
    "shape": [1, 3, 384, 288],
    "layout": "NCHW",
    "dynamic_axes": {},
    "color_format": "RGB",
    "normalization": {
      "scale": 1.0,
      "mean": [123.675, 116.28, 103.53],
      "std": [58.395, 57.12, 57.375]
    },
    "resize": {
      "method": "affine_person_crop",
      "target_size": [384, 288],
      "preserve_aspect_ratio": true,
      "pad_value": 0
    },
    "coordinate_origin": "top_left"
  },
  "batching": {
    "batch_axis": 0,
    "supports_dynamic_batch": false,
    "batch_size": 1
  },
  "outputs": [
    {
      "name": "keypoints",
      "dtype": "float32",
      "shape": [1, 133, 2],
      "rank": 3,
      "semantic": "keypoints",
      "keypoint_axis": 1,
      "keypoint_count": 133,
      "coordinate_space": "person_crop"
    },
    {
      "name": "keypoint_scores",
      "dtype": "float32",
      "shape": [1, 133],
      "rank": 2,
      "semantic": "keypoint_scores",
      "keypoint_axis": 1,
      "keypoint_count": 133,
      "coordinate_space": "person_crop"
    }
  ],
  "pose": {
    "estimator_type": "top_down_single_person",
    "requires_detector": true,
    "detector": {
      "required_role": "detector",
      "target_class_id": 0,
      "bbox_format": "xyxy",
      "bbox_coordinate_space": "source_image",
      "crop_policy": {
        "source": "detector_box",
        "expand_ratio": 1.25,
        "maintain_aspect_ratio": true
      },
      "compatible_model_families": ["yolo26"]
    },
    "input_source": "person_crop",
    "instances_per_input": "single",
    "keypoint_schema": "coco_wholebody_133",
    "keypoint_count": 133,
    "keypoint_labels": [
      "nose",
      "left_eye",
      "right_eye",
      "left_ear",
      "right_ear",
      "left_shoulder",
      "right_shoulder",
      "left_elbow",
      "right_elbow",
      "left_wrist",
      "right_wrist",
      "left_hip",
      "right_hip",
      "left_knee",
      "right_knee",
      "left_ankle",
      "right_ankle",
      "left_big_toe",
      "left_small_toe",
      "left_heel",
      "right_big_toe",
      "right_small_toe",
      "right_heel",
      "face_0",
      "face_1",
      "face_2",
      "face_3",
      "face_4",
      "face_5",
      "face_6",
      "face_7",
      "face_8",
      "face_9",
      "face_10",
      "face_11",
      "face_12",
      "face_13",
      "face_14",
      "face_15",
      "face_16",
      "face_17",
      "face_18",
      "face_19",
      "face_20",
      "face_21",
      "face_22",
      "face_23",
      "face_24",
      "face_25",
      "face_26",
      "face_27",
      "face_28",
      "face_29",
      "face_30",
      "face_31",
      "face_32",
      "face_33",
      "face_34",
      "face_35",
      "face_36",
      "face_37",
      "face_38",
      "face_39",
      "face_40",
      "face_41",
      "face_42",
      "face_43",
      "face_44",
      "face_45",
      "face_46",
      "face_47",
      "face_48",
      "face_49",
      "face_50",
      "face_51",
      "face_52",
      "face_53",
      "face_54",
      "face_55",
      "face_56",
      "face_57",
      "face_58",
      "face_59",
      "face_60",
      "face_61",
      "face_62",
      "face_63",
      "face_64",
      "face_65",
      "face_66",
      "face_67",
      "left_hand_root",
      "left_thumb_1",
      "left_thumb_2",
      "left_thumb_3",
      "left_thumb_4",
      "left_index_1",
      "left_index_2",
      "left_index_3",
      "left_index_4",
      "left_middle_1",
      "left_middle_2",
      "left_middle_3",
      "left_middle_4",
      "left_ring_1",
      "left_ring_2",
      "left_ring_3",
      "left_ring_4",
      "left_pinky_1",
      "left_pinky_2",
      "left_pinky_3",
      "left_pinky_4",
      "right_hand_root",
      "right_thumb_1",
      "right_thumb_2",
      "right_thumb_3",
      "right_thumb_4",
      "right_index_1",
      "right_index_2",
      "right_index_3",
      "right_index_4",
      "right_middle_1",
      "right_middle_2",
      "right_middle_3",
      "right_middle_4",
      "right_ring_1",
      "right_ring_2",
      "right_ring_3",
      "right_ring_4",
      "right_pinky_1",
      "right_pinky_2",
      "right_pinky_3",
      "right_pinky_4"
    ],
    "keypoint_score_default_threshold": 0.3,
    "bbox_required_for_output_mapping": true
  },
  "postprocessing": {
    "requires_nms": false,
    "confidence_threshold_default": 0.3,
    "map_keypoints_to_source_image": true
  },
  "overlay": {
    "draw_keypoints": true,
    "draw_skeleton": true,
    "keypoint_radius": 2,
    "line_width": 1,
    "score_threshold": 0.3,
    "color_format": "hex_rgb",
    "palette": {
      "body": "#00B7EB",
      "left": "#00C853",
      "right": "#FF5252",
      "feet": "#FFC107",
      "face": "#E040FB",
      "left_hand": "#64DD17",
      "right_hand": "#FF6E40",
      "low_confidence": "#9E9E9E"
    },
    "groups": {
      "body": { "labels": "coco_17", "color": "body" },
      "feet": {
        "labels": [
          "left_big_toe",
          "left_small_toe",
          "left_heel",
          "right_big_toe",
          "right_small_toe",
          "right_heel"
        ],
        "color": "feet"
      },
      "face": { "labels": "face_0..face_67", "color": "face" },
      "left_hand": { "labels": "left_hand_root..left_pinky_4", "color": "left_hand" },
      "right_hand": { "labels": "right_hand_root..right_pinky_4", "color": "right_hand" }
    },
    "skeleton": [
      { "type": "preset", "name": "coco_17_body", "group": "body", "color": "body" },
      { "type": "edge", "from": "left_ankle", "to": "left_big_toe", "group": "feet" },
      { "type": "edge", "from": "left_big_toe", "to": "left_small_toe", "group": "feet" },
      { "type": "edge", "from": "left_ankle", "to": "left_heel", "group": "feet" },
      { "type": "edge", "from": "right_ankle", "to": "right_big_toe", "group": "feet" },
      { "type": "edge", "from": "right_big_toe", "to": "right_small_toe", "group": "feet" },
      { "type": "edge", "from": "right_ankle", "to": "right_heel", "group": "feet" },
      { "type": "contour", "labels": "face_0..face_16", "closed": false, "group": "face" },
      { "type": "contour", "labels": "face_17..face_21", "closed": false, "group": "face" },
      { "type": "contour", "labels": "face_22..face_26", "closed": false, "group": "face" },
      { "type": "contour", "labels": "face_27..face_30", "closed": false, "group": "face" },
      { "type": "contour", "labels": "face_31..face_35", "closed": false, "group": "face" },
      { "type": "contour", "labels": "face_36..face_41", "closed": true, "group": "face" },
      { "type": "contour", "labels": "face_42..face_47", "closed": true, "group": "face" },
      { "type": "contour", "labels": "face_48..face_59", "closed": true, "group": "face" },
      { "type": "contour", "labels": "face_60..face_67", "closed": true, "group": "face" },
      { "type": "hand", "root": "left_hand_root", "group": "left_hand" },
      { "type": "hand", "root": "right_hand_root", "group": "right_hand" }
    ]
  }
}
```

## Authoring guidelines for future models

When adding a new model family or variant:

1. **Inspect the finalized ONNX graph** and copy actual tensor names, dtypes, and shapes into the sidecar.
2. **Set `requires_nms` from the host's required action**, not from exporter metadata or internal head design.
3. **Keep filenames stable** using full model names (`yolo26-nano`, not `yolo26n`). For precision-grouped artifacts, use a shared sidecar basename without the trailing precision suffix, such as `yolo26-nano_b2.json` for `yolo26-nano_b2_fp16.onnx`.
4. **Keep `display_name` free of batch and precision suffixes.** Use `YOLO26 Nano`, not `YOLO26 Nano B2` or `YOLO26 Nano B2 FP16`; batch and precision belong in `model_id`, filenames, and `batching`.
5. **Recompute `sha256`** whenever the ONNX artifact changes.
6. **Document family-specific field order** only in `outputs[].fields`; avoid family logic elsewhere in the schema.
7. **For pose estimators, inline the complete `keypoint_labels` array** and define `overlay` so consumers do not need hard-coded keypoint schemas.
8. **Do not embed export logs or training metadata** in the sidecar. Runtime-relevant artifact facts, such as available precision artifacts and a declarative startup batch conversion profile, are allowed.

### When `requires_nms` should be `true`

Set `requires_nms: true` when the ONNX output contains overlapping candidate boxes that the host must deduplicate with NMS (typical raw YOLO head exports).

### When `requires_nms` should be `false`

Set `requires_nms: false` when the ONNX output already provides a bounded set of detection rows per image that the host can filter directly (typical YOLO26 end-to-end `[2, 300, 6]` exports).

## Validation checklist

Before publishing a sidecar:

- [ ] `schema_version` is supported by Skellytracker
- [ ] `display_name` does not include batch size, precision, or other variant suffixes
- [ ] For single-artifact sidecars, `onnx.filename` matches the adjacent ONNX basename
- [ ] For precision-grouped sidecars, every `onnx.precision_artifacts.*.filename` exists and follows the sidecar's artifact naming convention
- [ ] For precision-grouped sidecars, `onnx.precision_artifacts` contains at least one precision artifact; no specific precision is required
- [ ] When precision dtype metadata appears in both `onnx.precision_artifacts.*.input_dtype` and `input.dtype_by_precision`, the precision keys and dtype values match
- [ ] `onnx.sha256` or every `onnx.precision_artifacts.*.sha256` matches the corresponding ONNX file on disk
- [ ] Input/output names and shapes match the ONNX graph for every published source artifact
- [ ] `batching.batch_size`, `input.shape[batch_axis]`, and fixed output batch dimensions agree when present
- [ ] `input.resize.target_size` agrees with fixed spatial dimensions in `input.shape` when both are present
- [ ] `outputs[].requires_nms` equals `postprocessing.requires_nms`
- [ ] If `batching.batch_conversion` is present, its `source_batch_size` agrees with the source artifact batch dimensions, `profile_id` matches `{family}-{role}-static-batch`, `rewrite_rules` lists all four YOLO26 rules for YOLO26 exports, `tensor_matchers.batch_offset_initializer.stride` matches the output instance cap, `target_batch_one.offset_initializer_name` matches the model role, `validation` shapes use `"target_batch"` placeholders, and generated ONNX artifacts are validated for requested batch dimensions before session creation
- [ ] `fields` order matches the model's actual output layout
- [ ] `person_class_id` and `filter_class_id` match the model label map
- [ ] Pose sidecars include `pose.requires_detector`, `pose.keypoint_count`, complete `pose.keypoint_labels`, and `overlay`
- [ ] `pose.keypoint_labels` length equals `pose.keypoint_count`
- [ ] Every overlay edge, contour, range, or preset resolves to labels in `pose.keypoint_labels`
- [ ] Top-down pose sidecars document the detector/crop requirement in `pose.detector`
- [ ] No export-time or training metadata is present

## Related files

- Batch converter: [`model_batch_converter/converter.py`](../model_batch_converter/converter.py) (`model_batch_convert`)
- Sidecar generator (YOLO-Exporter): [`yolo_sidecar.py`](https://github.com/domisjustanumber/YOLO-Exporter/blob/main/yolo_sidecar.py)
- Export entry point (YOLO-Exporter): [`export_all.py`](https://github.com/domisjustanumber/YOLO-Exporter/blob/main/export_all.py)
- Sidecar tests (YOLO-Exporter): [`tests/test_yolo_sidecar.py`](https://github.com/domisjustanumber/YOLO-Exporter/blob/main/tests/test_yolo_sidecar.py)
- Batch conversion tests (YOLO-Exporter): [`test_yolo26_det_batch_convert.py`](https://github.com/domisjustanumber/YOLO-Exporter/blob/main/test_yolo26_det_batch_convert.py), [`test_yolo26_pose_batch_convert.py`](https://github.com/domisjustanumber/YOLO-Exporter/blob/main/test_yolo26_pose_batch_convert.py)
