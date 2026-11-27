"""Comparison models of Sec. 6.1 (Tables 9, 10 and 19).

    frozen_cnn.py   ten ImageNet CNNs, frozen, with a two-layer head (one model per disease)
    finetune.py     end-to-end trainer and the fine-tuned models: standalone SwinECAT,
                    MedViT V2, MSTNet (DR), AES-Net (glaucoma), XV-AMD (AMD)
    medvit_v2.py    MedViT V2 re-implementation (from scratch)
    mstnet.py       MSTNet re-implementation
    aesnet.py       AES-Net re-implementation

MedViT V2, MSTNet and AES-Net are rebuilt from their papers' descriptions, with widths chosen
to match the parameter counts of Table 19; they are not the authors' code.
"""
from .finetune import build_finetune_model, train_finetune
from .frozen_cnn import FROZEN_CNNS, FrozenCNN, train_frozen_cnn

__all__ = ["FROZEN_CNNS", "FrozenCNN", "train_frozen_cnn", "build_finetune_model", "train_finetune"]
