import os
import numpy as np
import pandas as pd


def random_zero_out_pixels(data, zero_fraction=0.2, seed=42):

    if not 0 <= zero_fraction <= 1:
        raise ValueError("The missing rate must be within [0, 1].")

    rng = np.random.default_rng(seed)

    rows, cols = data.shape
    num_pixels = rows * cols
    num_zeros = int(num_pixels * zero_fraction)

    zero_indices = rng.choice(
        num_pixels,
        num_zeros,
        replace=False
    )

    mask = np.ones(num_pixels)
    mask[zero_indices] = 0

    return mask.reshape(data.shape)


def compute_distance(x, mask, train_num, train_cat, num_dim):

    diff_num = train_num - x[:num_dim]

    masked_diff_num = (
        diff_num ** 2
    ) * mask[np.newaxis, :num_dim]

    diff_cat = (
        train_cat != x[num_dim:]
    ).astype(float)

    masked_diff_cat = (
        diff_cat * mask[np.newaxis, num_dim:]
    )

    total_dist = (
        np.sum(masked_diff_num, axis=1)
        + np.sum(masked_diff_cat, axis=1)
    )

    valid_dim = np.sum(mask)

    dists = total_dist / (valid_dim + 1e-8)

    return dists


def build_train_knn(train_sample, train_mask, num_dim, k):

    num_train = train_sample.shape[0]

    if not 1 <= k < num_train:
        raise ValueError(
            "k must be smaller than the number of training samples."
        )

    if train_sample.shape != train_mask.shape:
        raise ValueError(
            "Training data and training mask must have the same shape."
        )

    final_train_indices = np.empty(
        (num_train, k + 1),
        dtype=np.int64
    )

    train_num = train_sample[:, :num_dim]
    train_cat = train_sample[:, num_dim:]

    for i in range(num_train):

        x = train_sample[i]
        mask = train_mask[i]

        dists = compute_distance(
            x=x,
            mask=mask,
            train_num=train_num,
            train_cat=train_cat,
            num_dim=num_dim
        )

        dists[i] = np.inf

        neighbor_idx = np.argsort(dists)[:k]

        final_train_indices[i, 0] = i
        final_train_indices[i, 1:] = neighbor_idx

    assert np.array_equal(
        final_train_indices[:, 0],
        np.arange(num_train)
    ), "Incorrect target sample placement."

    assert not np.any(
        final_train_indices[:, 1:]
        == np.arange(num_train)[:, None]
    ), "Self-neighbor detected in the training set."

    train_combined = train_sample[final_train_indices]

    return final_train_indices, train_combined


def build_test_knn(
    test_sample,
    train_sample,
    test_mask,
    num_dim,
    k
):

    num_test = test_sample.shape[0]
    num_train = train_sample.shape[0]

    if not 1 <= k <= num_train:
        raise ValueError(
            "Invalid number of test neighbors."
        )

    if test_sample.shape != test_mask.shape:
        raise ValueError(
            "Test data and test mask must have the same shape."
        )

    final_test_indices = np.empty(
        (num_test, k),
        dtype=np.int64
    )

    train_num = train_sample[:, :num_dim]
    train_cat = train_sample[:, num_dim:]

    for i in range(num_test):

        x = test_sample[i]
        mask = test_mask[i]

        dists = compute_distance(
            x=x,
            mask=mask,
            train_num=train_num,
            train_cat=train_cat,
            num_dim=num_dim
        )

        neighbor_idx = np.argsort(dists)[:k]

        final_test_indices[i] = neighbor_idx

    assert np.all(
        (final_test_indices >= 0)
        & (final_test_indices < num_train)
    ), "Invalid test neighbor indices."

    test_neighbors = train_sample[final_test_indices]

    test_sample_expanded = test_sample[:, None, :]

    test_combined = np.concatenate(
        [test_sample_expanded, test_neighbors],
        axis=1
    )

    assert np.array_equal(
        test_combined[:, 0, :],
        test_sample
    ), "Incorrect test sample placement."

    return final_test_indices, test_combined


def preprocess_all_missing_rates(
    train_path="./data/train_sample.csv",
    test_path="./data/test_sample.csv",
    save_dir="./data/preprocessed_knn",
    num_dim=6,
    k=10,
    missing_rates=(0.1, 0.2, 0.3, 0.4, 0.5),
    seed=42
):

    os.makedirs(save_dir, exist_ok=True)

    train_sample = pd.read_csv(
        train_path,
        header=0
    ).values

    test_sample = pd.read_csv(
        test_path,
        header=0
    ).values

    if train_sample.shape[1] != test_sample.shape[1]:
        raise ValueError(
            "Training and test sets must have the same number of features."
        )

    if not 0 <= num_dim <= train_sample.shape[1]:
        raise ValueError(
            "Invalid number of numerical attributes."
        )

    if not 1 <= k < train_sample.shape[0]:
        raise ValueError(
            "Invalid number of nearest neighbors."
        )

    if not np.all(np.isfinite(train_sample)):
        raise ValueError(
            "Training data contains missing or non-finite values."
        )

    if not np.all(np.isfinite(test_sample)):
        raise ValueError(
            "Test data contains missing or non-finite values."
        )

    np.save(
        os.path.join(save_dir, "train_sample.npy"),
        train_sample
    )

    np.save(
        os.path.join(save_dir, "test_sample.npy"),
        test_sample
    )

    print("=" * 60)
    print("REDIM Data Preprocessing")
    print("=" * 60)
    print(f"Training samples:       {train_sample.shape[0]}")
    print(f"Test samples:           {test_sample.shape[0]}")
    print(f"Total attributes:       {train_sample.shape[1]}")
    print(f"Numerical attributes:   {num_dim}")
    print(f"Categorical attributes: {train_sample.shape[1] - num_dim}")
    print(f"Number of neighbors:    {k}")
    print(f"Random seed:            {seed}")
    print("=" * 60)

    for rate in missing_rates:

        rate_int = int(round(rate * 100))

        print(f"\nProcessing missing rate: {rate_int}%")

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

        train_knn_indices, train_combined = build_train_knn(
            train_sample=train_sample,
            train_mask=train_mask,
            num_dim=num_dim,
            k=k
        )

        test_knn_indices, test_combined = build_test_knn(
            test_sample=test_sample,
            train_sample=train_sample,
            test_mask=test_mask,
            num_dim=num_dim,
            k=k
        )

        np.save(
            os.path.join(
                save_dir,
                f"train_mask_{rate_int}.npy"
            ),
            train_mask
        )

        np.save(
            os.path.join(
                save_dir,
                f"test_mask_{rate_int}.npy"
            ),
            test_mask
        )

        np.save(
            os.path.join(
                save_dir,
                f"train_knn_indices_{rate_int}.npy"
            ),
            train_knn_indices
        )

        np.save(
            os.path.join(
                save_dir,
                f"test_knn_indices_{rate_int}.npy"
            ),
            test_knn_indices
        )

        np.save(
            os.path.join(
                save_dir,
                f"train_combined_{rate_int}.npy"
            ),
            train_combined
        )

        np.save(
            os.path.join(
                save_dir,
                f"test_combined_{rate_int}.npy"
            ),
            test_combined
        )

        print(
            f"Training missing rate: "
            f"{1 - train_mask.mean():.4%}"
        )

        print(
            f"Test missing rate:     "
            f"{1 - test_mask.mean():.4%}"
        )

        print(
            f"Train combined shape:  "
            f"{train_combined.shape}"
        )

        print(
            f"Test combined shape:   "
            f"{test_combined.shape}"
        )

        print("Self-neighbor check:   Passed")
        print("Candidate pool check:  Passed")
        print(f"Missing rate {rate_int}% completed.")
        print("-" * 60)

    print("\nAll preprocessing tasks completed successfully.")


if __name__ == "__main__":

    preprocess_all_missing_rates(
        train_path="./data/train_sample.csv",
        test_path="./data/test_sample.csv",
        save_dir="./data/preprocessed_knn",
        num_dim=6,
        k=10,
        missing_rates=(0.1, 0.2, 0.3, 0.4, 0.5),
        seed=42
    )