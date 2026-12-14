from pathlib import Path
from typing import Callable


def fixdir(func: Callable[[], Path]):
    """Создает директорию, если её не существует."""
    def wrapper() -> Path:
        dir_path = func()
        if dir_path:
            dir_path.mkdir(parents=True, exist_ok=True)
        return dir_path
    return wrapper


def get_project_root() -> Path:
    """Возвращает корень проекта (папка, из которой запущен ноутбук)."""
    return Path.cwd()


def get_dataset_path() -> Path:
    """Возвращает путь к папке dataset."""
    path = get_project_root() / "dataset"
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset не найден: {path}. Ожидается папка dataset/ в корне проекта."
        )
    return path


def get_dataset_data_path() -> Path:
    """Возвращает путь к обучающим данным."""
    return get_dataset_path() / "train"


def get_dataset_images_path() -> Path:
    """Возвращает путь к обучающим изображениям."""
    return get_dataset_data_path() / "images"


def get_dataset_masks_path() -> Path:
    """Возвращает путь к маскам."""
    return get_dataset_data_path() / "masks"


def get_test_data_path() -> Path:
    """Возвращает путь к тестовым изображениям."""
    return get_dataset_path() / "test_64" / "images"


@fixdir
def get_weights_path() -> Path:
    """Возвращает папку с весами моделей."""
    return get_project_root() / "weights"


def get_best_model_path() -> Path:
    """Возвращает путь к лучшим весам."""
    return get_weights_path() / "best_model.pt"


def get_submission_path() -> Path:
    """Возвращает путь к submission.csv."""
    return get_project_root() / "submission.csv"
