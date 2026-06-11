import argparse
import logging

import torch
from torch.utils.data import DataLoader

import config
from data.dataset import Flickr8kEvalDataset, collate_eval
from models.matching_model import MatchingModel
from utils.attack import evaluate_under_attack


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", default=f"{config.CHECKPOINT_DIR}")
    parser.add_argument("--model", default=f"natural")
    parser.add_argument("--attack", default="pgd", choices=["fgsm", "pgd", "cw"])
    parser.add_argument("--epsilons", default="2/255,4/255,6/255,8/255")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--full-candidates", action="store_true", default=False,
                        help="Use full candidate text embeddings (not just batch) to create adversarial attacks")
    args = parser.parse_args()

    checkpoint_path =  f"{args.checkpoint_dir}/{args.model}/best_model.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
    logging.info(f"Device: {device}")

    model = MatchingModel().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    logging.info(f"Loaded: {checkpoint_path}")

    split = config.TEST_SPLIT if args.split == "test" else config.VAL_SPLIT
    dataset = Flickr8kEvalDataset(split)
    loader = DataLoader(
        dataset,
        batch_size=config.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_eval,
        pin_memory=True,
    )
    logging.info(f"Split: {args.split}  Samples: {len(dataset)}")

    epsilons = [eval(e) for e in args.epsilons.split(",")]
    ks = (1, 5, 10)
    results = evaluate_under_attack(model, loader, args.attack, epsilons, device, ks,
                                     full_candidates=args.full_candidates)

    print("\n" + "=" * 70)
    header = f"{'Attack: ' + args.attack.upper():<12} | {'ε':>8} | {'I→T R@1':>9} {'I→T R@5':>9} {'I→T R@10':>9} | {'T→I R@1':>9} {'T→I R@5':>9} {'T→I R@10':>9}"
    print(header)
    print("-" * 70)
    for key in ["clean"] + epsilons:
        i2t, t2i = results[key]
        eps_str = f"{key}"
        if isinstance(key, float):
            eps_str = f"{key:.5f}"
        print(f"  {args.attack.upper():<10} | {eps_str:>8} | {i2t[0]:>8.2f}% {i2t[1]:>8.2f}% {i2t[2]:>8.2f}% | {t2i[0]:>8.2f}% {t2i[1]:>8.2f}% {t2i[2]:>8.2f}%")
    print("=" * 70)


if __name__ == "__main__":
    main()
