"""Sequential single-model cache inference & on-demand XAI orchestrator for 8GB M2 RAM.

TODO(Phase 5): Load one `*_inference.pt` model at a time on MPS/CPU, execute inference + optional XAI,
and trigger `memory_utils` cleanup between models.
"""
