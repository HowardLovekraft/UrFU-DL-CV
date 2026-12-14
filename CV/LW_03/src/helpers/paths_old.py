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
    """Возвращает путь к проекту."""
    return Path.cwd()


def get_dataset_path() -> Path:
    """Возвращает путь к датасету."""
    path = get_project_root() / "dataset"
    if not path.exists():
        msg = "Dataset was not found! Place dataset into the 'src' folder."
        raise FileNotFoundError(msg)
    return path
    
def get_dataset_data_path() -> Path:
    """Возвращает путь к данным датасета."""
    return get_dataset_path() / 'train'

    
def get_dataset_images_path() -> Path:
    """Возвращает путь к изображениям."""
    return get_dataset_data_path() / 'images'

def get_dataset_masks_path() -> Path:
    """Возвращаеть путь к маскам."""
    return get_dataset_data_path() / 'masks'

def get_dataset_markup_path() -> Path:
    """Возвращает путь к разметке данных датасета."""
    return get_dataset_data_path() / 'train.csv'

def get_train_masks_path() -> Path:
    """Возвращает путь к маскам обучающей выборки."""
    return get_dataset_data_path() / 'train_train.csv'

def get_val_masks_path() -> Path:
    """Возвращаеть путь к маскам валидационной выборки."""
    return get_dataset_data_path() / 'train_val.csv'

def get_test_data_path() -> Path:
    """Возвращаеть путь к тестовым данным."""
    return (get_dataset_path() / 'test_64') / 'images'


@fixdir
def get_weights_path() -> Path:
    """Возвращаеть путь к весам моделей."""
    return get_project_root() / 'weights'