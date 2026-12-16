import argparse
import os
import random

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn, optim
from torch.nn import functional as F
from tqdm import tqdm

import dataloader as dl
from networks.GMVAE_OG import GMVAE


NUM_DIM = 6
CATEGORY_SIZES = (7, 16, 7, 14, 6, 5, 2, 41)
NUM_FEATURES = NUM_DIM + len(CATEGORY_SIZES)


def parse_args():
    parser = argparse.ArgumentParser(description="REDIM training and evaluation")
    parser.add_argument("--batch-size", type=int, default=32, choices=[32])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--K", type=int, default=10, choices=[10])
    parser.add_argument("--x-size", type=int, default=200, choices=[200])
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--w-size", type=int, default=128)
    parser.add_argument("--dataset", default="Adult", choices=["Adult"])
    parser.add_argument("--feature-type", default="c3d")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument(
        "--missing-rate", type=float, default=0.2,
        choices=[0.1, 0.2, 0.3, 0.4, 0.5]
    )
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")

    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def prepare_input(samples, mask, device):
    samples = samples.to(device)
    mask = mask.to(device)

    numeric_part = samples[:, :, :NUM_DIM]
    categorical_part = samples[:, :, NUM_DIM:]

    padding = torch.ones(
        (samples.size(0), samples.size(1) - 1, NUM_FEATURES),
        device=device
    )
    masks = torch.cat([mask.unsqueeze(1).float(), padding], dim=1)

    categorical_one_hot = torch.cat([
        F.one_hot(categorical_part[:, :, i].long() - 1, num_classes=n).float()
        for i, n in enumerate(CATEGORY_SIZES)
    ], dim=-1)

    one_hot = torch.cat([numeric_part, categorical_one_hot], dim=-1)

    categorical_mask = torch.cat([
        masks[:, :, NUM_DIM + i].unsqueeze(-1).expand(-1, -1, n)
        for i, n in enumerate(CATEGORY_SIZES)
    ], dim=-1)

    mask_hot = torch.cat([masks[:, :, :NUM_DIM], categorical_mask], dim=-1)
    input_tensor = (mask_hot * one_hot).float()

    return input_tensor, one_hot


def loss_function(output, train_sample, mu_w, logvar_w, qz,
                  mu_x, logvar_x, mu_px, logvar_px, likelihood, args):
    output = output.float()
    target = train_sample.float()

    numeric_loss = F.mse_loss(
        output[:, :NUM_DIM], target[:, :NUM_DIM], reduction="mean"
    )

    categorical_output = output[:, NUM_DIM:]
    categorical_target = target[:, NUM_DIM:]

    categorical_loss = 0
    start_idx = 0

    for i, num_classes in enumerate(CATEGORY_SIZES):
        end_idx = start_idx + num_classes
        logits = categorical_output[:, start_idx:end_idx]
        labels = categorical_target[:, i].long() - 1
        categorical_loss += F.cross_entropy(logits, labels)
        start_idx = end_idx

    recon_loss = categorical_loss + numeric_loss

    KLD_W = -0.5 * torch.sum(
        1 + logvar_w - mu_w.pow(2) - logvar_w.exp()
    )
    KLD_Z = torch.sum(qz * torch.log(args.K * qz + 1e-10))

    mu_x = mu_x.unsqueeze(-1)
    logvar_x = logvar_x.unsqueeze(-1).expand(-1, args.x_size, args.K)

    KLD_QX_PX = 0.5 * (
        (logvar_px - logvar_x)
        + (logvar_x.exp() + (mu_x - mu_px).pow(2)) / logvar_px.exp()
        - 1
    )

    qz = qz.unsqueeze(-1).expand(-1, args.K, 1)
    E_KLD_QX_PX = torch.sum(torch.bmm(KLD_QX_PX, qz))

    loss = recon_loss + KLD_W + E_KLD_QX_PX + KLD_Z - likelihood

    return loss, recon_loss, categorical_loss, numeric_loss, KLD_W, E_KLD_QX_PX, KLD_Z


def train(epoch, gmvae, train_loader, optimizer, args):
    gmvae.train()
    total_loss = 0.0

    train_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch}/{args.epochs}",
        dynamic_ncols=True,
        leave=True
    )

    for batch_idx, (train_sample, new_train_samples, train_mask) in enumerate(train_bar):
        train_sample = train_sample.to(args.device)
        input_tensor, one_hot = prepare_input(
            new_train_samples, train_mask, args.device
        )

        optimizer.zero_grad()

        mu_x, logvar_x, mu_px, logvar_px, qz, output, mu_w, logvar_w, likelihood = gmvae(
            input_tensor, one_hot
        )

        loss, _, _, _, _, _, _ = loss_function(
            output, train_sample, mu_w, logvar_w, qz,
            mu_x, logvar_x, mu_px, logvar_px, likelihood, args
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.detach().item()
        train_bar.set_postfix_str(f"loss={total_loss / (batch_idx + 1):.4f}")

    return total_loss / max(len(train_loader), 1)


def test(gmvae, test_loader, model_file, args):
    gmvae.load_state_dict(torch.load(model_file, map_location=args.device))
    gmvae.eval()

    total_squared_diff_observed = 0.0
    total_squared_diff_missing = 0.0
    total_pixels_observed = 0
    total_pixels_missing = 0
    all_categorical_true_missing = []
    all_categorical_pred_missing = []

    with torch.no_grad():
        for test_sample, new_test_samples, test_mask in test_loader:
            test_sample = test_sample.to(args.device)
            test_mask = test_mask.to(args.device)
            input_tensor, _ = prepare_input(new_test_samples, test_mask, args.device)

            _, _, _, _, _, output, _, _, _ = gmvae(input_tensor, input_tensor)

            numeric_output = output[:, :NUM_DIM]
            categorical_output = output[:, NUM_DIM:]
            numeric_target = test_sample[:, :NUM_DIM]
            categorical_target = test_sample[:, NUM_DIM:]
            mask_num = test_mask[:, :NUM_DIM]
            mask_cat = test_mask[:, NUM_DIM:]

            diff = numeric_output - numeric_target
            diff_obs = diff * mask_num
            diff_miss = diff * (1 - mask_num)

            total_squared_diff_observed += torch.sum(diff_obs.pow(2)).item()
            total_squared_diff_missing += torch.sum(diff_miss.pow(2)).item()
            total_pixels_observed += torch.sum(mask_num).item()
            total_pixels_missing += torch.sum(1 - mask_num).item()

            start_idx = 0
            for i, num_classes in enumerate(CATEGORY_SIZES):
                end_idx = start_idx + num_classes
                pred_block = categorical_output[:, start_idx:end_idx].argmax(dim=-1)
                true_block = categorical_target[:, i].long() - 1
                miss_idx = mask_cat[:, i] == 0

                if miss_idx.any():
                    all_categorical_true_missing.append(true_block[miss_idx].cpu())
                    all_categorical_pred_missing.append(pred_block[miss_idx].cpu())

                start_idx = end_idx

    rmse_obs = np.sqrt(total_squared_diff_observed / (total_pixels_observed + 1e-8))
    rmse_miss = np.sqrt(total_squared_diff_missing / (total_pixels_missing + 1e-8))

    if all_categorical_true_missing:
        all_true = torch.cat(all_categorical_true_missing).numpy()
        all_pred = torch.cat(all_categorical_pred_missing).numpy()
        f1 = f1_score(all_true, all_pred, average="micro")
    else:
        f1 = float("nan")

    print(f"Test Results - RMSE_obs: {rmse_obs:.4f}, RMSE_miss: {rmse_miss:.4f}, F1: {f1:.4f}")

    return rmse_obs, rmse_miss, f1


def main():
    args = parse_args()
    set_seed(args.seed)
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = dl.Adultloader(args.batch_size, args.missing_rate)
    if not len(train_loader) or not len(test_loader):
        raise ValueError("The training and test loaders must not be empty.")

    gmvae = GMVAE(args).to(args.device)
    optimizer = optim.Adam(gmvae.parameters(), lr=args.learning_rate)

    os.makedirs("./model", exist_ok=True)
    rate = int(round(args.missing_rate * 100))
    model_file = f"./model/{args.dataset}_K{args.K}_rate{rate}_seed{args.seed}_REDIM.pth"

    for epoch in range(1, args.epochs + 1):
        train(epoch, gmvae, train_loader, optimizer, args)

    torch.save(gmvae.state_dict(), model_file)
    print(f"Model saved to {model_file}")

    test(gmvae, test_loader, model_file, args)


if __name__ == "__main__":
    main()
