# tests/

Shape tests and data pipeline sanity checks. No training loop tests.

Every new encoder or model must have a shape test: given a batch of
tabular rows, assert the output shape is correct.

## Files

| File                   | Purpose              |
|------------------------|----------------------|
| `__init__.py`          | Package marker |
| `test_shapes.py`       | Shape tests for InteractionMapEncoder, InteractionMapViT, FTTransformerBaseline |
| `test_data_pipeline.py` | Data loading sanity checks: shapes, preprocessing, reproducibility, split integrity |
