"""Face extraction: video frames -> aligned face crops, masks and an extractor manifest.

Port of ``src_v3/extractor_v3.py``. Detectors, face selectors, mask reducers and per-dataset job
builders are registries; the orchestrator in :mod:`phdnet.extract.run` only wires them together.
"""
