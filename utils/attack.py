import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

import torchattacks


class AttackWrapper(nn.Module):
    def __init__(self, model: nn.Module, txt_embeds: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("txt_embeds", txt_embeds)

    def forward(self, images):
        img_embeds = self.model.encode_image(images)
        logit_scale = self.model.logit_scale.exp()
        logits = logit_scale * img_embeds @ self.txt_embeds.t()
        return logits

def fgsm_attack(model, images, captions, epsilon, **kwargs):
    model.eval()
    B = len(captions)
    with torch.no_grad():
        txt_embeds = model.encode_text(captions)
    wrapper = AttackWrapper(model, txt_embeds)
    labels = torch.arange(B, device=images.device)
    atk = torchattacks.FGSM(wrapper, eps=epsilon)
    images_adv = atk(images, labels)
    return images_adv.detach()

def pgd_attack(model, images, captions, epsilon, steps, alpha,
               loss_func="xent", random_start=True, **kwargs):
    model.eval()
    B = len(captions)
    with torch.no_grad():
        txt_embeds = model.encode_text(captions)
    wrapper = AttackWrapper(model, txt_embeds)
    labels = torch.arange(B, device=images.device)
    if loss_func == "xent":
        atk = torchattacks.PGD(wrapper, eps=epsilon, alpha=alpha,
                               steps=steps, random_start=random_start)
        images_adv = atk(images, labels)
    elif loss_func == "cw":
        images_adv = _pgd_cw(wrapper, images, labels, epsilon, steps, alpha)
    else:
        raise ValueError(f"Unknown loss_func: {loss_func}")
    return images_adv.detach()


def cw_loss(logits, y):
    num_classes = logits.size(1)
    label_mask = F.one_hot(y, num_classes).float()
    correct_logit = (label_mask * logits).sum(dim=1)
    wrong_logit = ((1 - label_mask) * logits - label_mask * 1e4).max(dim=1)[0]
    return -F.relu(correct_logit - wrong_logit + 50).sum()


def _pgd_cw(wrapper, images, labels, epsilon, steps, alpha):
    images_adv = images + torch.empty_like(images).uniform_(-epsilon, epsilon)
    images_adv = images_adv.detach()
    for _ in range(steps):
        images_adv = images_adv.detach().requires_grad_(True)
        logits = wrapper(images_adv)
        loss = cw_loss(logits, labels)
        grad = torch.autograd.grad(loss, images_adv)[0]
        images_adv = images_adv + alpha * grad.sign()
        delta = torch.clamp(images_adv - images, -epsilon, epsilon)
        images_adv = torch.clamp(images + delta, 0, 1)
    return images_adv.detach()

####


def evaluate_under_attack(model, dataloader, attack_name, epsilons, device, ks=(1, 5, 10), full_candidates=False):
    attack_map = {
        "fgsm": torchattacks.FGSM,
        "pgd": torchattacks.PGD,
        "cw": torchattacks.CW,
    }
    AttackCls = attack_map[attack_name.lower()]

    all_txt_embeds = []
    all_images = []
    all_flat_captions = []

    for images, captions_list in tqdm(dataloader, desc="Collecting"):
        images = images.to(device)
        flat = [caps[0] for caps in captions_list]
        with torch.no_grad():
            txt_embeds = model.encode_text(flat)
        all_txt_embeds.append(txt_embeds)
        all_images.append(images)
        all_flat_captions.extend(flat)

    all_txt_embeds = torch.cat(all_txt_embeds, dim=0)
    all_images = torch.cat(all_images, dim=0)

    results = {}

    with torch.no_grad():
        clean_img_embeds = []
        for i in tqdm(range(0, len(all_images), dataloader.batch_size), desc="Clean I->T"):
            batch = all_images[i:i + dataloader.batch_size].to(device)
            clean_img_embeds.append(model.encode_image(batch))
        clean_img_embeds = torch.cat(clean_img_embeds, dim=0)
        sim = clean_img_embeds @ all_txt_embeds.t()
        results["clean"] = _compute_recall(sim, ks, device)

    for eps in epsilons:
        adv_img_embeds = []
        mode = "full candidates" if full_candidates else "batch"
        print(f"\n--- Attack: {attack_name.upper()}  eps={eps}  [{mode}] ---")

        for i in tqdm(range(0, len(all_images), dataloader.batch_size)):
            batch_images = all_images[i:i + dataloader.batch_size].clone().to(device)
            B = len(batch_images)

            if full_candidates:
                wrapper = AttackWrapper(model, all_txt_embeds)
                labels = torch.arange(i, i + B, device=device)
            else:
                batch_captions = all_flat_captions[i:i + dataloader.batch_size]
                with torch.no_grad():
                    txt_embeds_batch = model.encode_text(batch_captions)
                wrapper = AttackWrapper(model, txt_embeds_batch)
                labels = torch.arange(B, device=device)

            if attack_name == "cw":
                attacker = AttackCls(wrapper, c=eps * 255, steps=100)
            else:
                attacker = AttackCls(wrapper, eps=eps)

            images_adv = attacker(batch_images, labels)

            with torch.no_grad():
                adv_img_embeds.append(model.encode_image(images_adv))

        adv_img_embeds = torch.cat(adv_img_embeds, dim=0)
        sim_adv = adv_img_embeds @ all_txt_embeds.t()
        results[eps] = _compute_recall(sim_adv, ks, device)

    return results


def _compute_recall(similarity, ks, device):
    n = similarity.size(0)
    i2t = -torch.ones(len(ks), device=device)
    t2i = -torch.ones(len(ks), device=device)
    labels = torch.arange(n, device=device)
    for i, k in enumerate(ks):
        _, topk = similarity.topk(k, dim=1)
        i2t[i] = sum(labels[j] in topk[j] for j in range(n)) / n * 100
        _, topk = similarity.topk(k, dim=0)
        t2i[i] = sum(labels[j] in topk[:, j] for j in range(n)) / n * 100
    return i2t, t2i
