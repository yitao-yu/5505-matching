import argparse
import os
import logging

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from data.dataset import Flickr8kTrainDataset, Flickr8kEvalDataset, collate_train, collate_eval
from models.matching_model import MatchingModel
from utils.metrics import evaluate_retrieval
from utils.attack import pgd_attack, fgsm_attack

def setup_logging():
    logging.basicConfig(
        filename=config.LOG_FILE,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    logging.getLogger().addHandler(console)

def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0
    pbar = tqdm(dataloader, desc="Training")
    for images, captions in pbar:
        images = images.to(device)
        optimizer.zero_grad()
        loss, _, _ = model(images, captions)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    return total_loss / len(dataloader)

def train_epoch_adv(model, dataloader, optimizer, device, epoch,
                    attack_fn=pgd_attack, epsilon=4/255, alpha=1/255, steps=5,
                    mix_ratio=0.5, adv_warmup=0,
                    **attack_kwargs):
    if adv_warmup > 0 and epoch < adv_warmup:
        curr_epsilon = epsilon * (epoch + 1) / adv_warmup
    else:
        curr_epsilon = epsilon

    model.train()
    total_loss = 0.0
    pbar = tqdm(dataloader, desc="Adv Training")
    for images, captions in pbar:
        images = images.to(device)

        if mix_ratio > 0.0:
            model.eval()
            images_adv = attack_fn(model, images, captions,
                                   epsilon=curr_epsilon, steps=steps, alpha=alpha,
                                   **attack_kwargs)
            model.train()

        optimizer.zero_grad()

        if mix_ratio < 1.0:
            loss_clean, _, _ = model(images, captions)
            ((1 - mix_ratio) * loss_clean).backward()
        else:
            loss_clean = 0.0

        if mix_ratio > 0.0:
            loss_adv, _, _ = model(images_adv, captions)
            (mix_ratio * loss_adv).backward()
        else:
            loss_adv = 0.0

        optimizer.step()
        display_loss = (1 - mix_ratio) * loss_clean + mix_ratio * loss_adv
        total_loss += float(display_loss)
        pbar.set_postfix({"loss": f"{float(display_loss):.4f}", "eps": f"{curr_epsilon:.5f}"})
    return total_loss / len(dataloader)

def validate(model, dataloader, device, ks=(1, 5, 10)):
    i2t, t2i = evaluate_retrieval(model, dataloader, device, ks)
    model.train()
    return i2t, t2i

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="natural",
                        choices=["natural", "fgsm", "pgd", "pgd_cw"])
    parser.add_argument("--epsilon", type=float, default=config.ADV_EPSILON)
    parser.add_argument("--alpha", type=float, default=config.ADV_ALPHA)
    parser.add_argument("--steps", type=int, default=config.ADV_STEPS)
    parser.add_argument("--mix_ratio", type=float, default=config.MIX_RATIO)
    parser.add_argument("--adv_warmup", type=int, default=config.ADV_WARMUP)
    args = parser.parse_args()

    setup_logging()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    logging.info(f"Mode: {args.mode}  epsilon={args.epsilon}  alpha={args.alpha}  steps={args.steps}")
    logging.info(f"mix_ratio={args.mix_ratio}  adv_warmup={args.adv_warmup}")

    train_dataset = Flickr8kTrainDataset()
    val_dataset = Flickr8kEvalDataset(config.VAL_SPLIT)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_train,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_eval,
        pin_memory=True,
    )
    logging.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    if args.mode == "natural":
        _ckpt = "natural"
        mix_ratio, adv_warmup = 0.0, 0
    elif args.mode == "fgsm":
        atk_kw = {"attack_fn": fgsm_attack}
        _ckpt = "fgsm"
        mix_ratio, adv_warmup = args.mix_ratio, args.adv_warmup
    elif args.mode == "pgd":
        atk_kw = {"attack_fn": pgd_attack}
        _ckpt = "pgd"
        mix_ratio, adv_warmup = args.mix_ratio, args.adv_warmup
    else:
        atk_kw = {"attack_fn": pgd_attack, "loss_func": "cw"}
        _ckpt = "pgd_cw"
        mix_ratio, adv_warmup = args.mix_ratio, args.adv_warmup

    model = MatchingModel().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS - config.WARMUP_EPOCHS)

    best_r1 = 0.0
    ks = (1, 5, 10)

    for epoch in range(config.EPOCHS):
        logging.info(f"\n=== Epoch {epoch + 1}/{config.EPOCHS} ===")

        if epoch < config.WARMUP_EPOCHS:
            for g in optimizer.param_groups:
                g["lr"] = config.LR * (epoch + 1) / config.WARMUP_EPOCHS

        if args.mode == "natural":
            train_loss = train_epoch(model, train_loader, optimizer, device)
        else:
            train_loss = train_epoch_adv(
                model, train_loader, optimizer, device, epoch,
                epsilon=args.epsilon, alpha=args.alpha, steps=args.steps,
                mix_ratio=mix_ratio, adv_warmup=adv_warmup, **atk_kw)

        if epoch >= config.WARMUP_EPOCHS:
            scheduler.step()

        i2t, t2i = validate(model, val_loader, device, ks)

        logging.info(
            f"Train Loss: {train_loss:.4f}  |  "
            f"I2T R@1: {i2t[0]:.2f} R@5: {i2t[1]:.2f} R@10: {i2t[2]:.2f}  |  "
            f"T2I R@1: {t2i[0]:.2f} R@5: {t2i[1]:.2f} R@10: {t2i[2]:.2f}"
        )

        current_r1 = (i2t[0] + t2i[0]) / 2
        if current_r1 > best_r1:
            best_r1 = current_r1
            checkpoint_path = os.path.join(config.CHECKPOINT_DIR,
                                           f"{_ckpt}/best_model.pth")
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
            logging.info(f"Saved best checkpoint (R@1: {best_r1:.2f}) -> {checkpoint_path}")

    logging.info(f"\nTraining finished. Best R@1: {best_r1:.2f}")

if __name__ == "__main__":
    main()
