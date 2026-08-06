import torch
from torch import nn
from torch.nn import functional as F
from torch import optim
import argparse
from networks.GMVAE_OG import GMVAE
import dataloader as dl
import numpy as np
from sklearn.metrics import f1_score
from tqdm import tqdm



parser = argparse.ArgumentParser(description='Gaussian Mixture VAE')
parser.add_argument('--batch-size', type=int, default=32, metavar='N',
                    help='input batch size for training (default: 32)')
parser.add_argument('--epochs', type=int, default=200, metavar='N',
                    help='number of epochs to train (default: 10)')
parser.add_argument('--seed', type=int, default=1, metavar='S',
                    help='random seed (default: 1)')
parser.add_argument('--K', type=int, metavar='N',
                    help='number of clusters')
parser.add_argument('--x-size', type=int, default=200, metavar='N',
                    help='dimension of x')
parser.add_argument('--hidden-size', type=int, default=512, metavar='N',
                    help='dimension of hidden layer')
parser.add_argument('--w-size', type=int, default=128, metavar='N',
                    help='dimension of w')
parser.add_argument('--dataset', help='dataset to use')
parser.add_argument('--feature-type', default='c3d', help='dataset to use')
parser.add_argument('--learning-rate', type=float, default=1e-4,
                    help='learning rate for optimizer')
parser.add_argument('--continuous', help='data is continuous',
					action='store_true')

args = parser.parse_args()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args.device = device
args.dataset = 'Adult'
args.K = 10

if args.dataset == 'Adult':
     train_loader , test_loader  = dl.Adultloader(args.batch_size)

if args.dataset == 'Adult':
    gmvae = GMVAE(args).to(device)


optimizer = optim.Adam(gmvae.parameters(), lr=args.learning_rate)
lam = torch.Tensor([100.0]).to(device)

def loss_function(output,train_sample,mask1s, mu_w, logvar_w,qz,
                  mu_x, logvar_x, mu_px, logvar_px, likelihood):

    output = output.float()
    input = train_sample.float()
    mask1s=mask1s[:,:6]
    numeric_output = output[:, :6]
    categorical_output = output[:, 6:]
    numeric_input = input[:, :6]
    categorical_input = input[:, 6:]

    # numeric_loss = F.binary_cross_entropy(numeric_output, numeric_images, reduction='sum')
    numeric_loss = F.mse_loss(
        numeric_output,
        numeric_input,
        reduction='mean'
    )

    categories_count = [7, 16, 7, 14, 6, 5, 2, 41]
    loss_fn = nn.CrossEntropyLoss()

    start_idx = 0
    categorical_loss = 0
    for feature_idx, num_classes in enumerate(categories_count):
        end_idx = start_idx + num_classes
        logits = categorical_output[:, start_idx:end_idx]
        target = categorical_input[:, feature_idx]
        target = target.long()
        target = target - 1
        loss = loss_fn(logits, target)
        categorical_loss += loss
        start_idx = end_idx
    recon_loss=categorical_loss+numeric_loss

    # 2. KL( q(w) || p(w) )
    KLD_W = -0.5 * torch.sum(1 + logvar_w - mu_w.pow(2) - logvar_w.exp())# 散度（KLD）
    # 3. KL( q(z) || p(z) )
    KLD_Z = torch.sum(qz * torch.log(args.K * qz + 1e-10))
    if args.dataset == 'spiral':
        KLD_Z = max(lam, KLD_Z)

    # 4. E_z_w[KL(q(x)|| p(x|z,w))]
    mu_x = mu_x.unsqueeze(-1)

    logvar_x = logvar_x.unsqueeze(-1)
    logvar_x = logvar_x.expand(-1, args.x_size, args.K)
    KLD_QX_PX = 0.5 * (((logvar_px - logvar_x) + \
                        ((logvar_x.exp() + (mu_x - mu_px).pow(2)) / logvar_px.exp())) \
                       - 1)

    qz = qz.unsqueeze(-1)
    qz = qz.expand(-1, args.K, 1)

    E_KLD_QX_PX = torch.sum(torch.bmm(KLD_QX_PX, qz))


    loss = recon_loss+KLD_W+ E_KLD_QX_PX+KLD_Z+(-likelihood)
    return loss, recon_loss, categorical_loss, numeric_loss, KLD_W, E_KLD_QX_PX,KLD_Z



def train(epoch):
    gmvae.train()

    total_loss = 0.0

    train_bar = tqdm(
        enumerate(train_loader),
        total=len(train_loader),
        desc=f"Epoch {epoch}/{args.epochs}",
        dynamic_ncols=True,
        leave=True
    )

    for batch_idx, (
        train_sample,
        new_train_samples,
        train_mask
    ) in train_bar:

        train_sample = train_sample.to(device)
        train_mask = train_mask.to(device)
        new_train_samples = new_train_samples.to(device)

        num_dim = 6

        # [N, K, 6]
        numeric_part = new_train_samples[:, :, :num_dim]

        # [N, K, 8]
        categorical_part = new_train_samples[:, :, num_dim:]

        # ==================================
        # 构造 mask
        # ==================================
        mask_expanded = train_mask.unsqueeze(dim=1)

        N, K, _ = numeric_part.shape

        padding = torch.ones(
            (N, 10, 14),
            device=device
        )

        masks = torch.cat(
            [mask_expanded.float(), padding],
            dim=1
        )

        # ==================================
        # 分类特征 one-hot
        # ==================================
        categories_count = [
            7, 16, 7, 14, 6, 5, 2, 41
        ]

        one_hot_list = []

        for i, num_classes in enumerate(categories_count):

            feature = (
                categorical_part[:, :, i].long() - 1
            )

            feature_one_hot = (
                torch.nn.functional.one_hot(
                    feature,
                    num_classes=num_classes
                ).float()
            )

            one_hot_list.append(feature_one_hot)

        cat_one_hot = torch.cat(
            one_hot_list,
            dim=-1
        )

        one_hot = torch.cat(
            [numeric_part, cat_one_hot],
            dim=-1
        )

        # ==================================
        # mask 转换为 one-hot 对应形式
        # ==================================
        mask_num = masks[:, :, :num_dim]
        mask_cat = masks[:, :, num_dim:]

        mask_cat_list = []

        for i, num_classes in enumerate(categories_count):

            current_mask = mask_cat[:, :, i]

            current_mask = (
                current_mask
                .unsqueeze(-1)
                .repeat(1, 1, num_classes)
            )

            mask_cat_list.append(current_mask)

        mask_cat = torch.cat(
            mask_cat_list,
            dim=-1
        )

        mask_hot = torch.cat(
            [mask_num, mask_cat],
            dim=-1
        ).to(device)

        # ==================================
        # 模型输入
        # ==================================
        input_tensor = mask_hot * one_hot
        input_tensor = input_tensor.float().to(device)

        # 清空上一批次的梯度
        optimizer.zero_grad()

        (
            mu_x,
            logvar_x,
            mu_px,
            logvar_px,
            qz,
            output,
            mu_w,
            logvar_w,
            likelihood
        ) = gmvae(
            input_tensor,
            one_hot
        )

        # ==================================
        # 计算损失
        # ==================================
        (
            loss,
            recon_loss,
            categorical_loss,
            numeric_loss,
            KLD_W,
            E_KLD_QX_PX,
            KLD_Z
        ) = loss_function(
            output,
            train_sample,
            train_mask,
            mu_w,
            logvar_w,
            qz,
            mu_x,
            logvar_x,
            mu_px,
            logvar_px,
            likelihood
        )

        # 反向传播
        loss.backward()

        # 更新模型参数
        optimizer.step()

        # ==================================
        # 更新平均 loss
        # ==================================
        total_loss += loss.detach().item()

        avg_loss = total_loss / (batch_idx + 1)

        # 进度条只显示 loss
        train_bar.set_postfix_str(
            f"loss={avg_loss:.4f}"
        )

    return total_loss / max(len(train_loader), 1)



model_file = './model/' + args.dataset + '_' + str(args.K) + 'REDIM.pth'

best_f1 = -1.0

for epoch in range(1, args.epochs + 1):

    avg_loss = train(epoch)

    # 每 10 个 epoch 测试一次
    if epoch % 10 != 0:
        continue
    with torch.no_grad():

        total_squared_diff_observed = 0.0
        total_squared_diff_missing = 0.0
        total_pixels_observed = 0.0
        total_pixels_missing = 0.0

        all_categorical_true_missing = []
        all_categorical_pred_missing = []

        for batch_idx, (
            test_sample,
            new_test_samples,
            test_mask
        ) in enumerate(test_loader):

            test_sample = test_sample.to(device)
            test_mask = test_mask.to(device)
            new_test_samples = new_test_samples.to(device)

            num_dim = 6

            numeric_part = new_test_samples[:, :, :num_dim]
            categorical_part = new_test_samples[:, :, num_dim:]

            # ==============================
            # 构造 mask
            # ==============================
            mask_expanded = test_mask.unsqueeze(dim=1)

            N, K, _ = numeric_part.shape

            padding = torch.ones(
                (N, 10, 14),
                device=device
            )

            masks = torch.cat(
                [mask_expanded.float(), padding],
                dim=1
            )

            # ==============================
            # 分类特征 one-hot
            # ==============================
            categories_count = [
                7, 16, 7, 14, 6, 5, 2, 41
            ]

            one_hot_list = []

            for i, num_classes in enumerate(categories_count):

                feature = (
                    categorical_part[:, :, i].long() - 1
                )

                feature_one_hot = (
                    torch.nn.functional.one_hot(
                        feature,
                        num_classes=num_classes
                    ).float()
                )

                one_hot_list.append(feature_one_hot)

            cat_one_hot = torch.cat(
                one_hot_list,
                dim=-1
            )

            one_hot = torch.cat(
                [numeric_part, cat_one_hot],
                dim=-1
            )

            # ==============================
            # mask 转换成 one-hot 对应形式
            # ==============================
            mask_num_input = masks[:, :, :num_dim]
            mask_cat_input = masks[:, :, num_dim:]

            mask_cat_list = []

            for i, num_classes in enumerate(categories_count):

                current_mask = mask_cat_input[:, :, i]

                current_mask = (
                    current_mask
                    .unsqueeze(-1)
                    .repeat(1, 1, num_classes)
                )

                mask_cat_list.append(current_mask)

            mask_cat_hot = torch.cat(
                mask_cat_list,
                dim=-1
            )

            mask_hot = torch.cat(
                [mask_num_input, mask_cat_hot],
                dim=-1
            ).to(device)

            # ==============================
            # 输入模型
            # ==============================
            input_tensor = mask_hot * one_hot
            input_tensor = input_tensor.float().to(device)

            (
                mu_x,
                logvar_x,
                mu_px,
                logvar_px,
                qz,
                output,
                mu_w,
                logvar_w,
                likelihood
            ) = gmvae(
                input_tensor,
                one_hot
            )

            # ==============================
            # 分离输出
            # ==============================
            numeric_output = output[:, :num_dim]
            categorical_output = output[:, num_dim:]

            # 测试阶段必须使用 test_sample
            numeric_images = test_sample[:, :num_dim]
            categorical_images = test_sample[:, num_dim:]

            # 测试阶段必须使用 test_mask
            mask_num = test_mask[:, :num_dim]
            mask_cat = test_mask[:, num_dim:]

            missing_mask_num = 1 - mask_num
            missing_mask_cat = 1 - mask_cat

            # ==============================
            # 数值 RMSE 数据统计
            # ==============================
            diff = numeric_output - numeric_images

            diff_obs = diff * mask_num

            total_squared_diff_observed += (
                torch.sum(diff_obs.pow(2)).item()
            )

            total_pixels_observed += (
                torch.sum(mask_num).item()
            )

            diff_miss = diff * missing_mask_num

            total_squared_diff_missing += (
                torch.sum(diff_miss.pow(2)).item()
            )

            total_pixels_missing += (
                torch.sum(missing_mask_num).item()
            )

            # ==============================
            # 分类缺失位置预测结果
            # ==============================
            start_idx = 0

            for i, num_classes in enumerate(categories_count):

                end_idx = start_idx + num_classes

                pred_block = categorical_output[
                    :, start_idx:end_idx
                ].argmax(dim=-1)

                true_block = (
                    categorical_images[:, i].long() - 1
                )

                miss_idx = missing_mask_cat[:, i] == 1

                if miss_idx.sum().item() > 0:

                    all_categorical_true_missing.append(
                        true_block[miss_idx].cpu()
                    )

                    all_categorical_pred_missing.append(
                        pred_block[miss_idx].cpu()
                    )

                start_idx = end_idx

        # ==============================
        # 计算测试指标
        # ==============================
        rmse_obs = np.sqrt(
            total_squared_diff_observed /
            (total_pixels_observed + 1e-8)
        )

        rmse_miss = np.sqrt(
            total_squared_diff_missing /
            (total_pixels_missing + 1e-8)
        )

        if len(all_categorical_true_missing) > 0:

            all_true = torch.cat(
                all_categorical_true_missing
            ).numpy()

            all_pred = torch.cat(
                all_categorical_pred_missing
            ).numpy()

            f1 = f1_score(
                all_true,
                all_pred,
                average="micro"
            )

        else:
            f1 = float("nan")

     
        if not np.isnan(f1) and f1 > best_f1:

            best_f1 = f1

            torch.save(
                gmvae.state_dict(),
                model_file
            )
           

def test():
    # 将状态字典加载到模型实例中

    model_file = './model/' + args.dataset + '_' + str(args.K) + 'REDIM.pth'
    
    gmvae.load_state_dict(torch.load(model_file))
    with torch.no_grad():


        total_squared_diff_observed = 0
        total_squared_diff_missing = 0
        total_pixels_observed = 0
        total_pixels_missing = 0
        all_categorical_true_missing = []
        all_categorical_pred_missing = []

        for batch_idx, (test_sample, new_test_samples, test_mask) in enumerate(test_loader):
            test_sample = test_sample.to(device)
            # print("train_sample:",train_sample.shape)
            test_mask = test_mask.to(device)
            new_test_samples = new_test_samples.to(device)

            num_dim = 6
            numeric_part = new_test_samples[:, :, :num_dim]  # [N, K, 6]
            categorical_part = new_test_samples[:, :, num_dim:]  # [N, K, C]

            # ======= 构造 mask =======
            mask_expanded = test_mask.unsqueeze(dim=1)  # [N,1,K+C]
            N, K, _ = numeric_part.shape
            padding = torch.ones((N, 10, 14), device=device)  # 直接在 GPU 上创建
            masks = torch.cat([mask_expanded.float(), padding], dim=1)  # [N,11,?]

            # ======= one-hot categorical =======
            categories_count = [7, 16, 7, 14, 6, 5, 2, 41]    # 每个特征类别数
            one_hot_list = []

            for i, num_classes in enumerate(categories_count):
                feature = categorical_part[:, :, i].long() - 1
                one_hot = torch.nn.functional.one_hot(feature, num_classes=num_classes).float()
                one_hot_list.append(one_hot)

            cat_one_hot = torch.cat(one_hot_list, dim=-1)  # [N,K,sum(categories)]
            one_hot = torch.cat([numeric_part, cat_one_hot], dim=-1)  # [N,K,6+sum(categories)]

            # ======= mask one-hot =======
            mask_num = masks[:, :, :num_dim]  # [N,11,6]
            mask_cat = masks[:, :, num_dim:]  # [N,11,9]
            mask_cat_list = []

            for i, num_classes in enumerate(categories_count):
                m = mask_cat[:, :, i]  # [N,11]
                m_expand = m.unsqueeze(-1).repeat(1, 1, num_classes)  # [N,11,num_classes]
                mask_cat_list.append(m_expand)

            mask_cat = torch.cat(mask_cat_list, dim=-1)
            mask_hot = torch.cat([mask_num, mask_cat], dim=-1)  # [N,11,6+sum(categories)]
            mask_hot = mask_hot.to(device)

            # ======= 输入模型 =======
            input_tensor = mask_hot * one_hot
            input_tensor = input_tensor.float().to(device)

            
            mu_x, logvar_x, mu_px, logvar_px, qz, output, mu_w, logvar_w, likelihood = gmvae(input_tensor,one_hot)

            # ======= 分离输出 =======
            numeric_output = output[:, :num_dim]  # [N,6]
            categorical_output = output[:, num_dim:]  # [N, sum(categories)]
            numeric_images = test_sample[:, :num_dim]
            categorical_images = test_sample[:, num_dim:]

            mask_num = test_mask[:, :num_dim]
            mask_cat = test_mask[:, num_dim:]
            missing_mask_cat = 1 - mask_cat  # 1=缺失




            diff = numeric_output - numeric_images

            # observed部分
            diff_obs = diff * mask_num
            total_squared_diff_observed += torch.sum(diff_obs.pow(2)).item()
            total_pixels_observed += torch.sum(mask_num).item()

            # missing部分
            diff_miss = diff * (1 - mask_num)
            total_squared_diff_missing += torch.sum(diff_miss.pow(2)).item()
            total_pixels_missing += torch.sum(1 - mask_num).item()

            # ======= 分类 F1（收集所有缺失值） =======
            start_idx = 0
            for i, num_classes in enumerate(categories_count):
                end_idx = start_idx + num_classes
                pred_block = categorical_output[:, start_idx:end_idx].argmax(dim=-1)
                true_block = categorical_images[:, i]-1

                miss_idx = missing_mask_cat[:, i] == 1
                if miss_idx.sum() > 0:
                    all_categorical_true_missing.append(true_block[miss_idx].cpu())
                    all_categorical_pred_missing.append(pred_block[miss_idx].cpu())
                start_idx = end_idx

        # 循环结束后计算最终指标
        # 数值 RMSE
        rmse_obs = np.sqrt(total_squared_diff_observed / (total_pixels_observed + 1e-8))
        rmse_miss = np.sqrt(total_squared_diff_missing / (total_pixels_missing + 1e-8))
        # rmse_total = np.sqrt((total_squared_diff_observed + total_squared_diff_missing) /
                            # (total_pixels_observed + total_pixels_missing + 1e-8))

        # 分类 F1
        if len(all_categorical_true_missing) > 0:
            all_true = torch.cat(all_categorical_true_missing).numpy()
            all_pred = torch.cat(all_categorical_pred_missing).numpy()
            f1 = f1_score(all_true, all_pred, average='micro')
        else:
            f1 = float('nan')

        print(f"Test Results -  RMSE_obs: {rmse_obs:.4f}, RMSE_miss: {rmse_miss:.4f}, F1: {f1:.4f}")

   
test()






