import logging

import torch
from torch.utils.data import DataLoader

import config
from data.dataset import Flickr8kEvalDataset, collate_eval
from models.matching_model import MatchingModel
from utils.metrics import evaluate_retrieval

import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", default=f"{config.CHECKPOINT_DIR}")
    parser.add_argument("--model", default=f"natural")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
    logging.info(f"Using device: {device}")

    checkpoint_path = f"{args.checkpoint_dir}/{args.model}/best_model.pth"
    model = MatchingModel().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    logging.info(f"Loaded checkpoint from {checkpoint_path}")

    test_dataset = Flickr8kEvalDataset(config.TEST_SPLIT)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_eval,
        pin_memory=True,
    )
    logging.info(f"Test samples: {len(test_dataset)}")

    ks = (1, 5, 10)
    i2t, t2i = evaluate_retrieval(model, test_loader, device, ks)

    logging.info("=" * 50)
    logging.info("Test Results:")
    logging.info(f"Image-to-Text  |  R@1: {i2t[0]:.2f}  R@5: {i2t[1]:.2f}  R@10: {i2t[2]:.2f}")
    logging.info(f"Text-to-Image  |  R@1: {t2i[0]:.2f}  R@5: {t2i[1]:.2f}  R@10: {t2i[2]:.2f}")
    logging.info("=" * 50)


if __name__ == "__main__":
    main()
