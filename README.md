# model_batch_converter

Sidecar-guided converter for static-batch ONNX exports. Reads `batching.batch_conversion` metadata from a runtime sidecar JSON file and rewrites a fixed-batch ONNX graph to a different batch size.

## Specification

The sidecar schema and batch-conversion profile format are documented in [`model_batch_converter/specs/sidecar-spec.md`](model_batch_converter/specs/sidecar-spec.md). The spec is packaged with the library and can be referenced after install:

```python
from model_batch_converter import read_sidecar_spec, sidecar_spec_path

spec_path = sidecar_spec_path()
spec_text = read_sidecar_spec()
```

## Usage

```python
from model_batch_converter import model_batch_convert

summary = model_batch_convert(
    "yolo26-nano_b2_fp16.onnx",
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
