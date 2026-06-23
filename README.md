# model_batch_converter

Sidecar-guided converter for static-batch YOLO26 ONNX exports. Reads `batching.batch_conversion` metadata from a runtime sidecar JSON file and rewrites a fixed-batch ONNX graph to a different batch size.

## Specification

The sidecar schema and batch-conversion profile format are documented in [`specs/sidecar-spec.md`](specs/sidecar-spec.md).

## Usage

```python
from model_batch_converter import yolo26_batch_convert

summary = yolo26_batch_convert(
    "yolo26-nano_b3_fp16.onnx",
    "yolo26-nano_b1_fp16.onnx",
    target_batch=1,
    sidecar=sidecar_dict,
)
```

Pass either a full sidecar dict (`sidecar=`) or a bare conversion profile (`batch_conversion=`).

## Development

```bash
uv sync --extra dev
uv run pytest
```
