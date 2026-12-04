"""Continued DINO pretraining of DINOv2 ViT-L/14 on open endoscopy images (round-6 lead 4, Claude, 2026-12-03).

Why: GutCore (ViT-L/14, 5.6M GI images from "more than ten hospitals") is the best WLE tower, +0.09-0.13
over the size-matched general-purpose DINOv2-L (59). Its pretraining set is not published, so it may
contain CAD-SEL images (decision C2). This builds an endoscopy encoder that cannot: HyperKvasir
(Baerum Hospital, Norway; 99,417 unlabelled + 10,662 labelled images, CC BY 4.0; Borgli et al.,
Sci Data 2020, doi:10.1038/s41597-020-00622-y; HF ``SimulaMet-HOST/HyperKvasir``). If it closes much
of the GutCore gap, that gap does not need CAD-SEL in GutCore's pretraining.

Recipe (continued pretraining in the style of ExPLoRA, arXiv 2406.10973: start from DINOv2, train only
the last blocks with the DINO objective on the new domain):
  * student = DINOv2-L (timm ``vit_large_patch14_dinov2.lvd142m``, dynamic image size) + a new DINO
    head (3-layer MLP 2048, bottleneck 256, 16,384 prototypes, weight-normalised last layer);
    teacher = EMA of the student (momentum 0.996 -> 1, cosine).
  * multi-crop: 2 global 224 px crops (scale 0.32-1) + 6 local 98 px crops (0.05-0.32), DINO colour
    jitter (mild hue), blur, solarisation, flips.
  * loss: DINO cross-entropy (teacher temperature 0.04, centring with momentum 0.9; student 0.1)
    + 0.1 x KoLeo on the student's global-crop CLS tokens (DINOv2).
  * epoch 1 trains the head only (frozen backbone; a random head would otherwise pull the pretrained
    blocks around); then the last ``--train-blocks`` blocks and the final norm train at a low LR.
  * the teacher backbone is the result, saved fp16 with the 37x37 position grid.

    python -m experiments.src.83_open_endoscopy_pretraining download
    python -m experiments.src.83_open_endoscopy_pretraining pretrain --epochs 10
Evaluate with 59: ``CADSEL_HKV_WEIGHTS=<teacher_backbone.pt> ... 59 --tower hkv_dinov2_l``.

Round 7 (Claude, 2026-12-04): more open data. REAL-Colon (Biffi et al., Sci Data 2024,
doi:10.1038/s41597-024-03359-0; figshare 22202866, CC BY 4.0): 60 full colonoscopy videos, 2.7M frames,
from four clinical studies (Europe, Japan, USA). Its 946 GB are one tar.gz per video, and figshare serves
~1.3 MB/s per connection, so ``download-realcolon`` streams each archive and keeps only its first
``--per-video`` frames. The archives store frames in shuffled order, so that prefix is a random sample of
the video. Frames are resized to a ``--short-side`` of 448 px. ``pretrain --roots A B --init RESUME``
then continues the HyperKvasir run on the union of both datasets.

    python -m experiments.src.83_open_endoscopy_pretraining download-realcolon --per-video 2000
    CADSEL_HKV_OUT=.../pretrain_rc python -m experiments.src.83_open_endoscopy_pretraining pretrain \
        --roots <hyperkvasir> <realcolon> --init <hyperkvasir>/pretrain/resume.pt --epochs 6
Evaluate with 59: ``CADSEL_HKVRC_WEIGHTS=<teacher_backbone.pt> ... 59 --tower hkvrc_dinov2_l``.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

ROOT = Path(os.environ.get("CADSEL_HKV_ROOT", Path(__file__).resolve().parents[2] / "external_data" / "hyperkvasir"))
OUT = Path(os.environ.get("CADSEL_HKV_OUT", ROOT / "pretrain"))
REPO, ZIPS = "SimulaMet-HOST/HyperKvasir", ("hyper-kvasir-unlabeled-images.zip", "hyper-kvasir-labeled-images.zip")
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
RC_ROOT = Path(os.environ.get("CADSEL_REALCOLON_ROOT", ROOT.parent / "realcolon"))
RC_ARTICLE = "https://api.figshare.com/v2/articles/22202866/files?page_size=1000"


def download(_args):
    from huggingface_hub import hf_hub_download
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in ZIPS:
        done = ROOT / f"{name}.extracted"
        if done.exists():
            continue
        path = hf_hub_download(REPO, name, repo_type="dataset", local_dir=ROOT)
        print(f"downloaded {name}", flush=True)
        with zipfile.ZipFile(path) as z:
            z.extractall(ROOT / name.removesuffix(".zip"))
        Path(path).unlink()
        done.write_text("ok")
        print(f"extracted {name}", flush=True)
    print(f"{len(image_list())} images under {ROOT}", flush=True)


def download_realcolon(args):
    """Stream each REAL-Colon frames archive and keep its first --per-video frames (shuffled order in the
    archive, so a random sample), resized to --short-side. One `<video>.done` marker per finished video."""
    import io
    import tarfile
    from concurrent.futures import ThreadPoolExecutor

    import requests
    RC_ROOT.mkdir(parents=True, exist_ok=True)
    files = sorted((f for f in requests.get(RC_ARTICLE, timeout=60).json() if f["name"].endswith("_frames.tar.gz")),
                   key=lambda f: f["name"])[:args.max_videos]
    print(f"{len(files)} REAL-Colon videos; keeping {args.per_video} frames each", flush=True)

    def one(f):
        video = f["name"].removesuffix("_frames.tar.gz")
        done = RC_ROOT / f"{video}.done"
        if done.exists():
            return 0
        out = RC_ROOT / video
        out.mkdir(exist_ok=True)
        for attempt in range(5):
            kept, t0, idx = 0, time.time(), []
            try:
                with requests.get(f["download_url"], stream=True, timeout=120) as r:
                    r.raise_for_status()
                    with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
                        for m in tar:
                            if not m.isfile() or not m.name.lower().endswith((".jpg", ".jpeg", ".png")):
                                continue
                            dst = out / (Path(m.name).stem + ".jpg")
                            data = tar.extractfile(m).read()
                            if not dst.exists():
                                with Image.open(io.BytesIO(data)) as raw:
                                    im = raw.convert("RGB")
                                s = args.short_side / min(im.size)
                                if s < 1:
                                    im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
                                tmp = dst.with_suffix(".part")
                                im.save(tmp, "JPEG", quality=90)
                                tmp.replace(dst)
                            kept += 1
                            # <video>_<frame>.jpg; some videos write the frame number as a float (5010.0)
                            idx.append(float(Path(m.name).stem.rsplit("_", 1)[-1]))
                            if kept >= args.per_video:
                                break
                # spread of the kept frame numbers: a random sample covers the whole video
                spread = dict(first=min(idx), median=float(np.median(idx)), last=max(idx)) if idx else {}
                done.write_text(json.dumps({"frames": kept, "seconds": round(time.time() - t0), **spread}))
                print(f"{video}: {kept} frames, frame numbers {spread} ({time.time() - t0:.0f}s)", flush=True)
                return kept
            except Exception as e:  # network drops: restart this video; finished frames are kept
                print(f"{video}: attempt {attempt + 1} failed: {e!r}", flush=True)
                time.sleep(30)
        print(f"{video}: GAVE UP", flush=True)
        return 0

    with ThreadPoolExecutor(args.workers) as pool:
        total = sum(pool.map(one, files))
    n_done = len(list(RC_ROOT.glob("*.done")))
    print(f"REAL-Colon: {n_done}/{len(files)} videos done, {total} frames this call", flush=True)
    if n_done < len(files):
        raise SystemExit("some REAL-Colon videos are missing; rerun to retry them")


def image_list(roots=None):
    roots = [Path(r) for r in roots] if roots else [ROOT]
    return sorted(str(p) for r in roots for p in r.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                  and OUT not in p.parents and "pretrain" not in p.relative_to(r).parts[:1])


class Solarize:
    def __init__(self, p):
        self.p = p

    def __call__(self, im):
        return ImageOps.solarize(im) if np.random.rand() < self.p else im


class Blur:
    def __init__(self, p):
        self.p = p

    def __call__(self, im):
        return im.filter(ImageFilter.GaussianBlur(np.random.uniform(0.1, 2.0))) if np.random.rand() < self.p else im


class MultiCrop(Dataset):
    def __init__(self, paths, n_local=6):
        jitter = T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.05)], p=0.8)
        norm = T.Compose([T.ToTensor(), T.Normalize(*IMAGENET)])
        flip = T.RandomHorizontalFlip()
        bic = T.InterpolationMode.BICUBIC
        self.g1 = T.Compose([T.RandomResizedCrop(224, (0.32, 1), interpolation=bic), flip, jitter,
                             T.RandomGrayscale(0.2), Blur(1.0), norm])
        self.g2 = T.Compose([T.RandomResizedCrop(224, (0.32, 1), interpolation=bic), flip, jitter,
                             T.RandomGrayscale(0.2), Blur(0.1), Solarize(0.2), norm])
        self.loc = T.Compose([T.RandomResizedCrop(98, (0.05, 0.32), interpolation=bic), flip, jitter,
                              T.RandomGrayscale(0.2), Blur(0.5), norm])
        self.paths, self.n_local = paths, n_local

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as raw:
            im = raw.convert("RGB")
        return [self.g1(im), self.g2(im)] + [self.loc(im) for _ in range(self.n_local)]


def collate(batch):
    return [torch.stack([b[i] for b in batch]) for i in range(len(batch[0]))]


class DINOHead(nn.Module):
    def __init__(self, dim, out=16384, hidden=2048, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        self.last = nn.utils.parametrizations.weight_norm(nn.Linear(bottleneck, out, bias=False))
        self.last.parametrizations.weight.original0.data.fill_(1)
        self.last.parametrizations.weight.original0.requires_grad = False

    def forward(self, x):
        return self.last(F.normalize(self.mlp(x), dim=-1))


def backbone():
    import timm
    return timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
                             dynamic_img_size=True)


def cls_tokens(model, x, n_frozen, frozen_no_grad=True):
    x = model.norm_pre(model.patch_drop(model._pos_embed(model.patch_embed(x))))
    with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen_no_grad):
        for blk in model.blocks[:n_frozen]:
            x = blk(x)
    for blk in model.blocks[n_frozen:]:
        x = blk(x)
    return model.norm(x)[:, 0]


def koleo(x, eps=1e-8):
    x = F.normalize(x.float(), dim=-1)
    with torch.no_grad():
        d = x @ x.t()
        d.fill_diagonal_(-2)
        nn_idx = d.argmax(1)
    dist = (x - x[nn_idx]).norm(dim=-1)
    return -torch.log(dist + eps).mean()


def cosine(step, total, start, end):
    return end + (start - end) * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))


def pretrain(args):
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    paths = image_list(args.roots)
    if len(paths) < 100_000 and not args.smoke:
        raise SystemExit(f"only {len(paths)} images under {args.roots or ROOT}; run `download` first")
    if args.smoke:
        paths = paths[:args.batch * 6]
    loader = DataLoader(MultiCrop(paths), batch_size=args.batch, shuffle=True, drop_last=True,
                        num_workers=args.workers, collate_fn=collate, pin_memory=True, persistent_workers=True)
    student = backbone().to(device)
    dim, depth = student.num_features, len(student.blocks)
    n_frozen = depth - args.train_blocks
    head = DINOHead(dim).to(device)
    teacher, teacher_head = copy.deepcopy(student).eval(), copy.deepcopy(head).eval()
    for p in list(teacher.parameters()) + list(teacher_head.parameters()):
        p.requires_grad_(False)
    for p in student.parameters():
        p.requires_grad_(False)
    trainable = [p for b in student.blocks[n_frozen:] for p in b.parameters()] + list(student.norm.parameters())
    head_params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": head_params, "lr": args.head_lr, "name": "head"},
                             {"params": trainable, "lr": 0.0, "name": "backbone"}], weight_decay=0.05)
    center = torch.zeros(1, head.last.weight.shape[0], device=device)
    steps_per_epoch, total = len(loader), args.epochs * len(loader)
    start_epoch, step = 0, 0
    resume = OUT / "resume.pt"
    if args.init and not resume.exists():
        # continue an earlier run (e.g. HyperKvasir only) on new data: weights, heads and centre carry over;
        # the optimiser, schedule and epoch count start afresh, and there is no head-only epoch
        rs = torch.load(args.init, map_location=device, weights_only=False)
        student.load_state_dict(rs["student"])
        head.load_state_dict(rs["head"])
        teacher.load_state_dict(rs["teacher"])
        teacher_head.load_state_dict(rs["teacher_head"])
        center = rs["center"]
        print(f"initialised from {args.init} (its epoch {rs['epoch']})", flush=True)
    if resume.exists():
        rs = torch.load(resume, map_location=device, weights_only=False)
        student.load_state_dict(rs["student"])
        head.load_state_dict(rs["head"])
        teacher.load_state_dict(rs["teacher"])
        teacher_head.load_state_dict(rs["teacher_head"])
        opt.load_state_dict(rs["opt"])
        center, start_epoch = rs["center"], rs["epoch"]
        step = start_epoch * steps_per_epoch
        print(f"resumed after epoch {start_epoch}", flush=True)
    log = (OUT / "log.jsonl").open("a")
    print(f"{len(paths)} images, {steps_per_epoch} steps/epoch, training blocks {n_frozen}-{depth - 1} + norm "
          f"({sum(p.numel() for p in trainable) / 1e6:.1f}M) after a head-only epoch", flush=True)
    for epoch in range(start_epoch, args.epochs):
        head_only = epoch == 0 and not args.init
        for p in trainable:
            p.requires_grad_(not head_only)
        student.train(not head_only)
        head.train()
        t0, sums = time.time(), {"dino": 0.0, "koleo": 0.0}
        for crops in loader:
            crops = [c.to(device, non_blocking=True) for c in crops]
            lr_scale = cosine(step, total, 1.0, 0.01) * min(1.0, (step + 1) / 500)
            for g in opt.param_groups:
                g["lr"] = (args.head_lr if g["name"] == "head" else (0.0 if head_only else args.backbone_lr)) * lr_scale
            m = cosine(step, total, 0.996, 1.0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    t_out = teacher_head(cls_tokens(teacher, torch.cat(crops[:2]), depth)).float()
                    t_prob = F.softmax((t_out - center) / 0.04, dim=-1).chunk(2)
                g_cls = cls_tokens(student, torch.cat(crops[:2]), depth if head_only else n_frozen)
                l_cls = cls_tokens(student, torch.cat(crops[2:]), depth if head_only else n_frozen)
                s_out = [x.float() / 0.1 for x in head(torch.cat([g_cls, l_cls])).split(
                    [len(crops[0])] * len(crops))]
            dino, n_terms = 0.0, 0
            for i, tp in enumerate(t_prob):
                for j, so in enumerate(s_out):
                    if i != j:
                        dino = dino + torch.sum(-tp * F.log_softmax(so, dim=-1), dim=-1).mean()
                        n_terms += 1
            dino = dino / n_terms
            kl = sum(koleo(c) for c in g_cls.chunk(2)) / 2
            loss = dino + 0.1 * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params + trainable, 3.0)
            opt.step()
            with torch.no_grad():
                for ps, pt in zip(list(student.parameters()) + list(head.parameters()),
                                  list(teacher.parameters()) + list(teacher_head.parameters())):
                    pt.mul_(m).add_(ps.detach(), alpha=1 - m)
                center.mul_(0.9).add_(t_out.mean(0, keepdim=True), alpha=0.1)
            sums["dino"] += float(dino)
            sums["koleo"] += float(kl)
            step += 1
            if step % 100 == 0:
                print(f"  epoch {epoch + 1} step {step % steps_per_epoch}/{steps_per_epoch} dino {float(dino):.4f} "
                      f"koleo {float(kl):.4f} teacher-entropy {float(-(t_prob[0] * t_prob[0].clamp_min(1e-12).log()).sum(-1).mean()):.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        rec = {"epoch": epoch + 1, "head_only": head_only, "seconds": round(time.time() - t0),
               **{k: v / steps_per_epoch for k, v in sums.items()}}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        torch.save({k: v.half() for k, v in teacher.state_dict().items()}, OUT / "teacher_backbone.pt")
        torch.save({"student": student.state_dict(), "head": head.state_dict(), "teacher": teacher.state_dict(),
                    "teacher_head": teacher_head.state_dict(), "opt": opt.state_dict(), "center": center,
                    "epoch": epoch + 1}, resume)
    (OUT / "done.json").write_text(json.dumps({"epochs": args.epochs, "images": len(paths),
                                               "roots": [str(r) for r in (args.roots or [ROOT])],
                                               "init": str(args.init) if args.init else None,
                                               "train_blocks": args.train_blocks, "batch": args.batch,
                                               "backbone_lr": args.backbone_lr, "head_lr": args.head_lr}))
    print("done", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download")
    rc = sub.add_parser("download-realcolon")
    rc.add_argument("--per-video", type=int, default=2000)
    rc.add_argument("--short-side", type=int, default=448)
    rc.add_argument("--workers", type=int, default=8)
    rc.add_argument("--max-videos", type=int, default=None, help="smoke tests")
    t = sub.add_parser("pretrain")
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--train-blocks", type=int, default=4)
    t.add_argument("--backbone-lr", type=float, default=2e-5)
    t.add_argument("--head-lr", type=float, default=5e-4)
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--smoke", action="store_true")
    t.add_argument("--roots", nargs="+", help="image folders (default: the HyperKvasir root)")
    t.add_argument("--init", help="resume.pt of an earlier run to continue from, on new data")
    args = p.parse_args()
    {"download": download, "download-realcolon": download_realcolon, "pretrain": pretrain}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
