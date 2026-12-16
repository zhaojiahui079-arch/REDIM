import os
import numpy as np
import torch


def Adultloader(batchSize, missing_rate=0.2):
    """
    missing_rate 可以传入：
    0.1, 0.2, 0.3, 0.4, 0.5
    """

    save_dir = "./data/preprocessed_knn"
    rate_int = int(missing_rate * 100)
    

    # ======================
    # 读取预处理好的数据
    # ======================
    train_sample = np.load(os.path.join(save_dir, "train_sample.npy"), allow_pickle=True)
    test_sample = np.load(os.path.join(save_dir, "test_sample.npy"), allow_pickle=True)

    train_mask = np.load(os.path.join(save_dir, f"train_mask_{rate_int}.npy"), allow_pickle=True)
    test_mask = np.load(os.path.join(save_dir, f"test_mask_{rate_int}.npy"), allow_pickle=True)

    train_combined = np.load(os.path.join(save_dir, f"train_combined_{rate_int}.npy"), allow_pickle=True)
    test_combined = np.load(os.path.join(save_dir, f"test_combined_{rate_int}.npy"), allow_pickle=True)

    # ======================
    # 构建 DataLoader
    # ======================
    train_dataset = list(zip(train_sample, train_combined, train_mask))

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batchSize,
        shuffle=True,
        drop_last=False
    )

    test_dataset = list(zip(test_sample, test_combined, test_mask))

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batchSize,
        shuffle=False,
        drop_last=False
    )

    return train_loader, test_loader