import torch

def evaluate_retrieval(model, dataloader, device, ks=(1, 5, 10)):
    model.eval()
    all_img_embeds = []
    all_txt_embeds = []
    all_captions = []

    with torch.no_grad():
        for images, captions_list in dataloader:
            images = images.to(device)
            img_embeds = model.encode_image(images)
            flat_captions = []
            for caps in captions_list:
                flat_captions.extend(caps[:1])
            txt_embeds = model.encode_text(flat_captions)

            all_img_embeds.append(img_embeds)
            all_txt_embeds.append(txt_embeds)

    all_img_embeds = torch.cat(all_img_embeds, dim=0)
    all_txt_embeds = torch.cat(all_txt_embeds, dim=0)

    n = all_img_embeds.size(0)
    similarity = all_img_embeds @ all_txt_embeds.t()

    i2t = -torch.ones(len(ks))
    t2i = -torch.ones(len(ks))
    for i, k in enumerate(ks):
        _, topk = similarity.topk(k, dim=1)
        labels = torch.arange(n, device=device)
        i2t[i] = sum(labels[j] in topk[j] for j in range(n)) / n * 100
        _, topk = similarity.topk(k, dim=0)
        t2i[i] = sum(labels[j] in topk[:, j] for j in range(n)) / n * 100

    return i2t, t2i
