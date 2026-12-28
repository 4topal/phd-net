"""Face extraction: video frames -> aligned face crops, masks and an extractor manifest.

Port of the reference extractor. Detectors, face selectors, mask reducers and per-dataset job
builders are registries; the orchestrator in :mod:`phdnet.extract.run` only wires them together.
"""
