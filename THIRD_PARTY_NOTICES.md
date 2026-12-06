# Third-party code

`vendor/ultralytics` contains the modified Ultralytics 8.4.153 implementation.
Its AGPL-3.0 license and original source headers are preserved. All datasets
share this library; VOC uses `vendor/overlays/voc_engine_trainer.py` to preserve
its training loop. Dataset-specific adapters are in `src/datasets/`.
