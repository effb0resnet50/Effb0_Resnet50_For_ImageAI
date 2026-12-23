"""

Modules
-------
config      experiment configuration (one JSON file per work_dir)
jpeg_qf     JPEG quality-factor estimation from quantization tables
data        TrueFake indexing, official split, protocols P1/P2/P2b, local uint8 cache
models      EfficientNet-B0, ResNet-50, end-to-end fusion network K5 (and its
            same-architecture controls k5ee, k5rr)
train       resumable training (checkpoint every epoch, Colab-safe)
infer       logits / penultimate features on every split
calibrate   temperature scaling
fusion      fusion rules K1-K6, the constant-gate control K6c, threshold selection
metrics     BA, AUC, TPR, TNR, F1, ECE ...
stats       exact McNemar, Holm, DeLong, bootstrap, Yule's Q, oracle
bias_check  metadata-only classifier (shortcut test)
figures     every figure of the paper (English labels)
report      tables (CSV + Markdown), results.json, auto-written results text
pipeline    the stages called by the Colab notebook
smoke       synthetic TrueFake-like dataset for a CPU smoke test
"""

__version__ = "2.0.0"
