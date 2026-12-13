"""Exact (MD5) and near-duplicate (pHash) deduplication before train/val/test splitting.

TODO(Phase 1): Implement MD5 hashing and pHash clustering (`hash_size=8`, `hamming_threshold=4`)
to prevent train/val/test data leakage.
"""
