import os
import numpy as np
from torch.utils.data import Dataset


class BaseDataset(Dataset):
    """
    用于 Stage 0 的基础数据集加载器。
    读取原始的 npz 文件，label 包含 0-8 所有的类别。
    """

    def __init__(self, data_dir, split='train', transform=None):
        self.transform = transform
        self.sample_list = []

        folder_name = "train" if split == 'train' else "val"
        folder_path = os.path.join(data_dir, folder_name)

        if not os.path.exists(folder_path):
            raise FileNotFoundError(f"找不到原始数据集目录: {folder_path}")

        file_names = [f for f in os.listdir(folder_path) if f.endswith('.npz')]
        for name in file_names:
            self.sample_list.append(os.path.join(folder_path, name))

        print(f"--- Stage 0 {split} Dataset Loaded: {len(self.sample_list)} samples ---")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        case_path = self.sample_list[idx]
        data = np.load(case_path)
        image, label = data['image'], data['label']

        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=0)

        sample = {'image': image, 'label': label.astype(np.float32)}
        if self.transform:
            sample = self.transform(sample)
        return sample


class BaseTestDataset(Dataset):
    """用于 3D 预测的原始测试集"""

    def __init__(self, data_dir):
        self.sample_list = []
        folder_path = data_dir
        if os.path.exists(folder_path):
            self.sample_list = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if
                                f.endswith('.npz') or f.endswith('.npy')]

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        case_path = self.sample_list[idx]
        data = np.load(case_path)
        image, label = data['image'], data['label']
        if image.ndim == 3:
            image = np.expand_dims(image, axis=0)
        return {'image': image, 'label': label.astype(np.float32), 'path': case_path}
