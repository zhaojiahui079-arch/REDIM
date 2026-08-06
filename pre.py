import os
import numpy as np
import pandas as pd


def random_zero_out_pixels(data, zero_fraction=0.2, seed=42):
    """
    生成随机缺失 mask。
    mask = 1 表示观测位置
    mask = 0 表示缺失位置
    """
    rng = np.random.default_rng(seed)

    rows, cols = data.shape
    num_pixels = rows * cols
    num_zeros = int(num_pixels * zero_fraction)

    zero_indices = rng.choice(num_pixels, num_zeros, replace=False)

    mask = np.ones(num_pixels)
    mask[zero_indices] = 0
    mask = mask.reshape(data.shape)

    return mask


def build_train_knn(train_sample, train_mask, num_dim, k):
    """
    为训练集构建 KNN。
    训练集 KNN 包含自己，所以取 k + 1 个邻居。
    输出 shape: [num_train, k + 1, dim]
    """
    num_train = train_sample.shape[0]
    final_train_indices = []

    train_num = train_sample[:, :num_dim]
    train_cat = train_sample[:, num_dim:]

    for i in range(num_train):
        x = train_sample[i]
        mask = train_mask[i]

        # ======================
        # 数值部分
        # ======================
        diff_num = train_num - x[:num_dim]
        masked_diff_num = (diff_num ** 2) * mask[np.newaxis, :num_dim]

        # ======================
        # 分类部分
        # ======================
        x_cat = x[num_dim:]
        diff_cat = (train_cat != x_cat).astype(float)
        masked_diff_cat = diff_cat * mask[np.newaxis, num_dim:]

        # ======================
        # 合并距离
        # ======================
        total_dist = np.sum(masked_diff_num, axis=1) + np.sum(masked_diff_cat, axis=1)

        valid_dim = np.sum(mask)
        dists = total_dist / (valid_dim + 1e-8)

        # 训练集包含自己，所以取 k + 1
        nearest_idx = np.argsort(dists)[:k + 1]

        final_train_indices.append(nearest_idx)

    final_train_indices = np.array(final_train_indices)

    train_combined = train_sample[final_train_indices]

    return final_train_indices, train_combined


def build_test_knn(test_sample, train_sample, test_mask, num_dim, k):
    """
    为测试集构建 KNN。
    测试集从训练集中找 k 个邻居，然后拼接测试样本自身。
    输出 shape: [num_test, k + 1, dim]
    """
    num_test = test_sample.shape[0]
    final_test_indices = []

    train_num = train_sample[:, :num_dim]
    train_cat = train_sample[:, num_dim:]

    for i in range(num_test):
        x = test_sample[i]
        mask = test_mask[i]

        # ======================
        # 数值部分
        # ======================
        diff_num = train_num - x[:num_dim]
        masked_diff_num = (diff_num ** 2) * mask[np.newaxis, :num_dim]

        # ======================
        # 分类部分
        # ======================
        x_cat = x[num_dim:]
        diff_cat = (train_cat != x_cat).astype(float)
        masked_diff_cat = diff_cat * mask[np.newaxis, num_dim:]

        # ======================
        # 合并距离
        # ======================
        total_dist = np.sum(masked_diff_num, axis=1) + np.sum(masked_diff_cat, axis=1)

        valid_dim = np.sum(mask)
        dists = total_dist / (valid_dim + 1e-8)

        # 测试集只从训练集中找 k 个邻居
        nearest_idx = np.argsort(dists)[:k]

        final_test_indices.append(nearest_idx)

    final_test_indices = np.array(final_test_indices)

    # 取测试样本的训练集邻居
    new_test_samples = train_sample[final_test_indices]

    # 测试样本自身扩展为 [num_test, 1, dim]
    test_sample_expanded = test_sample[:, None, :]

    # 拼接测试样本 + k 个邻居
    test_combined = np.concatenate([test_sample_expanded, new_test_samples], axis=1)

    return final_test_indices, test_combined


def preprocess_all_missing_rates(
    train_path="./data/train_sample.csv",
    test_path="./data/test_sample.csv",
    save_dir="./data/preprocessed_knn",
    num_dim=8,
    k=10,
    missing_rates=(0.1, 0.2,0.3,0.4,0.5),
    seed=42
):
    os.makedirs(save_dir, exist_ok=True)

    # 读取原始训练集和测试集
    train_sample = pd.read_csv(train_path, header=0).values
    test_sample = pd.read_csv(test_path, header=0).values

    # 保存原始数据，方便 loader 直接调用
    np.save(os.path.join(save_dir, "train_sample.npy"), train_sample)
    np.save(os.path.join(save_dir, "test_sample.npy"), test_sample)

    for rate in missing_rates:
        rate_int = int(rate * 100)

        print(f"正在处理缺失率 {rate_int}% ...")

        # 为不同缺失率生成固定 mask
        train_mask = random_zero_out_pixels(
            train_sample,
            zero_fraction=rate,
            seed=seed + rate_int
        )

        test_mask = random_zero_out_pixels(
            test_sample,
            zero_fraction=rate,
            seed=seed + rate_int + 1000
        )

        # 构建训练集 KNN
        train_knn_indices, train_combined = build_train_knn(
            train_sample=train_sample,
            train_mask=train_mask,
            num_dim=num_dim,
            k=k
        )

        # 构建测试集 KNN
        test_knn_indices, test_combined = build_test_knn(
            test_sample=test_sample,
            train_sample=train_sample,
            test_mask=test_mask,
            num_dim=num_dim,
            k=k
        )

        # 保存 mask
        np.save(os.path.join(save_dir, f"train_mask_{rate_int}.npy"), train_mask)
        np.save(os.path.join(save_dir, f"test_mask_{rate_int}.npy"), test_mask)

        # 保存 KNN 索引
        np.save(os.path.join(save_dir, f"train_knn_indices_{rate_int}.npy"), train_knn_indices)
        np.save(os.path.join(save_dir, f"test_knn_indices_{rate_int}.npy"), test_knn_indices)

        # 保存最终 KNN 组合数据
        np.save(os.path.join(save_dir, f"train_combined_{rate_int}.npy"), train_combined)
        np.save(os.path.join(save_dir, f"test_combined_{rate_int}.npy"), test_combined)

        print(f"缺失率 {rate_int}% 处理完成")
        print("train_combined shape:", train_combined.shape)
        print("test_combined shape:", test_combined.shape)
        print("-" * 50)


if __name__ == "__main__":
    preprocess_all_missing_rates(
        train_path="./data/train_sample.csv",
        test_path="./data/test_sample.csv",
        save_dir="./data/preprocessed_knn",
        num_dim=8,
        k=10,
        missing_rates=(0.1, 0.2,0.3,0.4,0.5),
        seed=42
    )