import torch
import numpy as np
import random
from scipy import ndimage


def random_rot_flip(image, label):
    """
    image: [C, H, W]
    label: [H, W]
    """
    k = np.random.randint(0, 4)

    image = np.rot90(image, k, axes=(1, 2))
    label = np.rot90(label, k, axes=(0, 1))

    axis = np.random.randint(0, 2)

    image = np.flip(image, axis=axis + 1).copy()
    label = np.flip(label, axis=axis).copy()

    return image, label


def random_rotate(image, label):
    """
    image: [C, H, W]
    label: [H, W]
    """
    angle = np.random.randint(-20, 20)

    image = ndimage.rotate(
        image,
        angle,
        axes=(1, 2),
        reshape=False,
        order=1,
        mode='constant',
        cval=0
    )

    label = ndimage.rotate(
        label,
        angle,
        axes=(0, 1),
        reshape=False,
        order=0,
        mode='constant',
        cval=0
    )

    return image, label


class ToTensor(object):
    def __call__(self, sample):
        image = np.ascontiguousarray(
            sample['image'],
            dtype=np.float32
        )

        label = np.ascontiguousarray(
            sample['label']
        )

        return {
            'image': torch.from_numpy(image),
            'label': torch.from_numpy(label).long()
        }


class RandomGenerator(object):
    def __init__(self):
        self.to_tensor = ToTensor()

    def __call__(self, sample):
        image = sample['image']
        label = sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)

        elif random.random() > 0.5:
            image, label = random_rotate(image, label)

        sample = {
            'image': image,
            'label': label
        }

        return self.to_tensor(sample)