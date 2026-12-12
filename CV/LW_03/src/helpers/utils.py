from typing import TypedDict

import numpy as np
import torch
from torch import nn


class EpochTrainMetrics(TypedDict):
    """Метрики эпохи обучения на трейне."""
    train_loss: float
    train_iou: float


class EpochValMetrics(TypedDict):
    """Метрики эпохи обучения на валидации."""
    val_loss: float
    val_iou: float


class MlflowEpochMetrics(EpochTrainMetrics, EpochValMetrics):
    """Метрики эпохи, логирующиеся Mlflow."""
    pass


class AdamWConfig(TypedDict):
    """
    Типизирует гиперпараметры оптимизатора AdamW.

    Для использования в оптимизаторе - распаковать 
    объект через double star expression
    """
    lr: float


class UNetParams(TypedDict):
    """Гиперпараметры модели UNet++."""
    encoder_name: str
    encoder_weights: str
    

class HyperParams(TypedDict):
    """Гиперпараметры процесса обучения."""
    epochs: int
    learning_rate: float
    batch_size: int
    optimizer: str


class MlflowHyperParams(UNetParams, HyperParams):
    """Гиперпараметры для логирования в Mlflow."""
    pass


def count_trainable_params(model: nn.Module) -> int:
    """Возвращает число обучаемых параметров модели."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def rle_encode_tensor(mask_tensor: torch.Tensor) -> str:
    """
    Encode a PyTorch binary mask tensor into Kaggle-style RLE string.
    
    Args:
        mask_tensor: torch.Tensor of shape (H, W) or (1, H, W)
                     dtype: bool, int, or float (will be thresholded at 0.5 if float)
    
    Returns:
        str: RLE string (e.g., "1 3 10 5 ...") or empty string if no foreground
    """
    # Убираем лишние измерения
    if mask_tensor.ndim == 3:
        if mask_tensor.shape[0] == 1:
            mask_tensor = mask_tensor.squeeze(0)
        else:
            raise ValueError(
                f"Expected single-channel mask, got shape: {mask_tensor.shape}"
            )
    
    # Переводим на CPU и в numpy
    mask = mask_tensor.detach().cpu().numpy()
    
    # Бинаризуем, если нужно
    if mask.dtype == np.float32 or mask.dtype == np.float64:
        mask = mask > 0.5
    else:
        mask = mask.astype(bool)
    
    # Проверка на пустую маску
    if mask.sum() == 0:
        return ""
    
    # RLE в column-major порядке (Kaggle стандарт)
    pixels = mask.T.flatten()  # <-- ВАЖНО: .T для column-major
    pixels = np.concatenate([[0], pixels, [0]])  # паддинг
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    
    return ' '.join(str(x) for x in runs)


def rle_decode(rle_string: str, shape: tuple[int, ...]) -> np.ndarray:
    if not rle_string or rle_string == "-1" or rle_string.strip() == "":
        return np.zeros(shape, dtype=np.uint8)

    rle = np.array(rle_string.split(), dtype=int)
    starts = rle[0::2] - 1
    lengths = rle[1::2]

    flat_mask = np.zeros(shape[0] * shape[1], dtype=np.uint8)

    for start, length in zip(starts, lengths):
        flat_mask[start : start + length] = 1

    # ВАЖНО: order='F', потому что encode использует mask.T.flatten()
    mask = flat_mask.reshape(shape, order='F')
    return mask
