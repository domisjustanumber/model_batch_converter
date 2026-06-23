"""Sidecar-guided batch conversion for static-batch ONNX exports."""

from model_batch_converter.converter import StaticBatchRewriteSummary, model_batch_convert

__all__ = ["StaticBatchRewriteSummary", "model_batch_convert"]
