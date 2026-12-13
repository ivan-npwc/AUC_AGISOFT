# -*- coding: utf-8 -*-
"""
auc_core - counting Steller sea lions and northern fur seals (adults and pups) on orthomosaics with
four ONNX models (YOLO26-seg), on the GPU (CUDA / DirectML / OpenVINO) or the CPU. Independent of Metashape.
"""
__version__ = "0.1.0"

from . import devices  # noqa: F401
from .pipeline import (CODE, COLOR, DEFAULTS, GROUPS, LABEL, MODEL_FILE, OUTPUT_KEYS, SPECIES, SPECIES_KEYS,  # noqa: F401
                       SSL_GROUPS, SSL_SPLIT_KEYS, AucModel, AucPipeline, Cancelled, cuda_gpus, device_target,
                       group_map50, model_status, ort_info, resolve_device, split_fur_seals, split_sea_lions, ssl_season,
                       load_group_model, split_sea_lions_morph, split_fur_seals_morph, outline_shape,
                       harem_outlines, one_point, PUP_TOO_BIG)
