"""Golden tests load real plugins: keep them on CPU, as the pods run."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
