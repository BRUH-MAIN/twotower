"""Experiment 108 (8b / 8c): clinical concepts and zero-shot diagnosis from LOCAL vision-language models
(literature round 7, lead 8; agy 1-2, 5; Codex F1 + F2; Claude session executor, 2026-12-10).
Patient images are processed only on this laptop; nothing is sent to any hosted service.

Models: EUS Ssdaizi/Qwen3-VL-2B-Sono (Apache-2.0, bf16); WLE Qwen/Qwen3-VL-4B-Instruct (Apache-2.0, 4-bit NF4 via
bitsandbytes). MedGemma is not used (gated licence: the user's decision).

Image: the frame cropped to the largest annotated box + 50% per side (the lesion central, with surrounding wall /
mucosa), at most 448 x 448 pixels to the processor. BACKGROUND control: the same crop with the lesion region
(box + 10%) filled with the mean colour of the rest. BLANK control: a mid-grey 448 x 448 image (answer bias).

Forced-choice scoring (no free text): the question is followed by lettered options; the score is the next-token
probability of each legal letter, renormalised over the legal letters. Option order is cycled (all cyclic
permutations) and the per-answer probabilities averaged. Prompts name no disease, size or location (8b).
Concept questions (fixed before scoring; each asked as a statement and its antonym, options Yes / No / Cannot tell):
  WLE (prefix "Look at the lesion in the centre of this endoscopic image.")
    depression  "Is there a central depression or dimple on the lesion surface?" |
                "Is the lesion surface evenly rounded, without any central depression?"
    redness     "Is the lesion redder than the surrounding mucosa?" |
                "Is the lesion paler than, or the same colour as, the surrounding mucosa?"
    yellow      "Does the lesion have a yellowish colour?" | "Is the lesion free of any yellowish colour?"
    erosion     "Is there an erosion or ulcer on the lesion surface?" |
                "Is the lesion surface intact, without erosion or ulcer?"
    smooth      "Is the lesion surface smooth?" | "Is the lesion surface rough or irregular?"
    vessels     "Are prominent or dilated blood vessels visible on the lesion surface?" |
                "Is the lesion surface free of prominent blood vessels?"
    border      "Is the border between the lesion and the surrounding mucosa sharp?" |
                "Does the lesion blend gradually into the surrounding mucosa?"
  EUS (prefix "Look at the lesion in the centre of this endoscopic ultrasound image.")
    hypoechoic  "Is the lesion darker (hypoechoic) than the surrounding wall?" |
                "Is the lesion brighter (hyperechoic) than the surrounding wall?"
    homogeneous "Is the inside of the lesion uniform (homogeneous)?" |
                "Is the inside of the lesion mixed or patchy (heterogeneous)?"
    margin      "Is the lesion border clear and smooth?" | "Is the lesion border unclear or irregular?"
    anechoic    "Does the lesion contain black, fluid-like (anechoic) areas?" |
                "Is the lesion free of black, fluid-like areas?"
    layer       "Does the lesion reach the thick dark muscle layer of the wall?" |
                "Is the lesion separate from the thick dark muscle layer of the wall?"
  (the cushion sign needs probe pressure, so it cannot be assessed on stills and is not asked)
  concept score = 0.5 * [(P(yes) - P(no) | statement) - (P(yes) - P(no) | antonym)]
8c zero-shot: "Which diagnosis best fits this lesion?" with options neuroendocrine tumour / leiomyoma / lipoma /
  inflammatory or other non-neoplastic lesion (4 cyclic orders). Raw VLM embedding: mean of the last-layer hidden
  states over the image tokens of the same forward pass (the model-matched tower).

Heads (patient means over frames; 63's nested folds, seeds 42/123/7; 98's head: standardised class-balanced
logistic, C on select); tasks binary and subtype; WLE on all 641, EUS on the 421 EUS patients:
  t         the project tower (frozen GutCore WLE / USFM EUS, eval view)
  t_vc      t + VLM concept scores            t_vcbg   t + background-view concept scores
  t_hc      t + hand-crafted (WLE: 93's 26 non-geometry + 108a's 7; EUS: 74's 11 + 108a's 4)
  t_hc_vc   t_hc + VLM concept scores         vc / hc  concept blocks alone          vemb  raw VLM embedding
Per-patient log loss (3-seed mean probabilities), balanced accuracy, paired class-stratified bootstrap (2000).
PRIMARY panel per modality x task (Holm across it; populations all / eus and rectal):
  t_vc - t, t_hc_vc - t_hc, vc - hc, t_vc - t_vcbg
GATE (fixed before scoring): the VLM concept block is kept if (t_vc - t or t_hc_vc - t_hc) lowers log loss with Holm
p < 0.05 or vc - hc is positive in balanced accuracy with Holm p < 0.05, AND t_vc - t_vcbg favours the lesion view
(point estimate), AND the blank-image answer bias is reported. 8c (zero-shot and vemb) is a descriptive baseline.

    python -m experiments.src.108_vlm_concepts check --modality EUS     # cached-prefix vs full-forward letters (fp32 head)
    python -m experiments.src.108_vlm_concepts score --modality EUS     # then --modality WLE
    python -m experiments.src.108_vlm_concepts heads
Outputs: experiments/results/108_concepts/vlm_{eus,wle}.npz (patient means), vlm_{scores,losses}.csv, vlm/oof/
"""
from __future__ import annotations

import argparse
import copy
import pickle
import importlib
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

screen = importlib.import_module("experiments.src.63_clinical_fusion_screen")
e54, e49, e44 = screen.e54, screen.e49, screen.e44
e92 = importlib.import_module("experiments.src.92_size_grading")
from cadsel.data import read_yolo_label  # noqa: E402

OUT = screen.PROJECT_ROOT / "experiments/results/108_concepts"
WEIGHTS = {"EUS": screen.PROJECT_ROOT / "external_data/weights/qwen3vl_2b_sono",
           "WLE": screen.PROJECT_ROOT / "external_data/weights/qwen3vl_4b_instruct"}
PREFIX = {"WLE": "Look at the lesion in the centre of this endoscopic image.",
          "EUS": "Look at the lesion in the centre of this endoscopic ultrasound image."}
CONCEPTS = {
    "WLE": {"depression": ("Is there a central depression or dimple on the lesion surface?",
                           "Is the lesion surface evenly rounded, without any central depression?"),
            "redness": ("Is the lesion redder than the surrounding mucosa?",
                        "Is the lesion paler than, or the same colour as, the surrounding mucosa?"),
            "yellow": ("Does the lesion have a yellowish colour?", "Is the lesion free of any yellowish colour?"),
            "erosion": ("Is there an erosion or ulcer on the lesion surface?",
                        "Is the lesion surface intact, without erosion or ulcer?"),
            "smooth": ("Is the lesion surface smooth?", "Is the lesion surface rough or irregular?"),
            "vessels": ("Are prominent or dilated blood vessels visible on the lesion surface?",
                        "Is the lesion surface free of prominent blood vessels?"),
            "border": ("Is the border between the lesion and the surrounding mucosa sharp?",
                       "Does the lesion blend gradually into the surrounding mucosa?")},
    "EUS": {"hypoechoic": ("Is the lesion darker (hypoechoic) than the surrounding wall?",
                           "Is the lesion brighter (hyperechoic) than the surrounding wall?"),
            "homogeneous": ("Is the inside of the lesion uniform (homogeneous)?",
                            "Is the inside of the lesion mixed or patchy (heterogeneous)?"),
            "margin": ("Is the lesion border clear and smooth?", "Is the lesion border unclear or irregular?"),
            "anechoic": ("Does the lesion contain black, fluid-like (anechoic) areas?",
                         "Is the lesion free of black, fluid-like areas?"),
            "layer": ("Does the lesion reach the thick dark muscle layer of the wall?",
                      "Is the lesion separate from the thick dark muscle layer of the wall?")}}
YNC = ("Yes", "No", "Cannot tell")
DX_Q = "Which diagnosis best fits this lesion?"
DX = ("neuroendocrine tumour", "leiomyoma", "lipoma", "inflammatory or other non-neoplastic lesion")
LETTERS = "ABCD"
MAX_SIDE = 448


def questions(mod):
    """(key, text, answers in the order shown) for every prompt; key = (kind, name, polarity, permutation)."""
    out = []
    for name, (pos, neg) in CONCEPTS[mod].items():
        for pol, q in (("pos", pos), ("neg", neg)):
            for r in range(3):
                order = YNC[r:] + YNC[:r]
                out.append(((name, pol, r), q, order))
    for r in range(4):
        out.append((("dx", "dx", r), DX_Q, DX[r:] + DX[:r]))
    return out


def prompt_text(mod, q, order):
    opts = "\n".join(f"{LETTERS[i]}. {a}" for i, a in enumerate(order))
    return f"{PREFIX[mod]} {q}\n{opts}\nAnswer with the letter only."


# ------------------------------------------------------------------------------------------ images
def views(sample):
    with Image.open(sample.image) as im0:
        im = im0.convert("RGB")
    W, H = im.size
    boxes = []
    for _c, cx, cy, bw, bh in read_yolo_label(sample.label):
        x1, x2 = int(max(0, (cx - bw / 2) * W)), int(min(W, (cx + bw / 2) * W))
        y1, y2 = int(max(0, (cy - bh / 2) * H)), int(min(H, (cy + bh / 2) * H))
        if x2 - x1 > 4 and y2 - y1 > 4:
            boxes.append((x1, y1, x2, y2))
    x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    bw, bh = x2 - x1, y2 - y1
    c = (max(0, x1 - bw // 2), max(0, y1 - bh // 2), min(W, x2 + bw // 2), min(H, y2 + bh // 2))
    crop = np.asarray(im.crop(c)).copy()
    L = (max(0, x1 - bw // 10) - c[0], max(0, y1 - bh // 10) - c[1], min(W, x2 + bw // 10) - c[0],
         min(H, y2 + bh // 10) - c[1])
    bg = crop.copy()
    keep = np.ones(crop.shape[:2], bool)
    keep[L[1]:L[3], L[0]:L[2]] = False
    fill = crop[keep].mean(0) if keep.any() else crop.reshape(-1, 3).mean(0)
    bg[L[1]:L[3], L[0]:L[2]] = fill.astype(np.uint8)

    def fit(a):
        img = Image.fromarray(a)
        s = MAX_SIDE / max(img.size)
        return img.resize((max(28, round(img.size[0] * s)), max(28, round(img.size[1] * s))), Image.BICUBIC) if s < 1 else img
    return fit(crop), fit(bg)


# ------------------------------------------------------------------------------------------ model
def load(mod, device):
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    path = WEIGHTS[mod]
    kw = dict(dtype=torch.bfloat16, device_map={"": device})
    if mod == "WLE":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    model = Qwen3VLForConditionalGeneration.from_pretrained(path, **kw).eval()
    proc = AutoProcessor.from_pretrained(path)
    letters = [proc.tokenizer.encode(x, add_special_tokens=False) for x in LETTERS]
    assert all(len(t) == 1 for t in letters), letters
    return model, proc, [t[0] for t in letters]


def split_template(proc, image, mod):
    """Chat-template the image + a placeholder question, split at the placeholder: (prefix inputs, suffix text)."""
    msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "QQQSPLIT"}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pre, post = text.split("QQQSPLIT")
    return pre, post


def letter_logits(model, h, letter_ids):
    """fp32 letter logits from final hidden states (rows: prompts): only the letter rows of lm_head, in float32, so
    the bf16 rounding of full-vocabulary logits (a step of 0.125 at |logit| ~ 20) does not move near-tied letters."""
    W = model.lm_head.weight[letter_ids].float()
    assert W.dim() == 2 and W.shape[1] == h.shape[-1], W.shape
    return h.float() @ W.T


@torch.no_grad()
def score_image(model, proc, letter_ids, image, mod, qs, device, chunk=24):
    """Letter probabilities for every prompt in qs on one image (cached image prefix), plus the image embedding."""
    pre, post = split_template(proc, image, mod)
    inp = proc(text=[pre], images=[image], return_tensors="pt").to(device)
    model.model.rope_deltas = None
    out = model(**inp, use_cache=True, output_hidden_states=True)
    past = out.past_key_values
    img_tok = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    mask = inp["input_ids"][0] == img_tok
    emb = out.hidden_states[-1][0][mask].float().mean(0).cpu().numpy()
    conts = [proc.tokenizer.encode(prompt_text(mod, q, order) + post, add_special_tokens=False) for _, q, order in qs]
    probs = []
    pad = proc.tokenizer.pad_token_id or 0
    for s in range(0, len(conts), chunk):
        part = conts[s:s + chunk]
        Lmax = max(len(c) for c in part)
        ids = torch.full((len(part), Lmax), pad, dtype=torch.long)
        for i, c in enumerate(part):
            ids[i, :len(c)] = torch.tensor(c)
        cache = copy.deepcopy(past)
        cache.batch_repeat_interleave(len(part))
        h = model.model(input_ids=ids.to(device), past_key_values=cache, use_cache=True).last_hidden_state
        last = torch.tensor([len(c) - 1 for c in part], device=device)
        lg = letter_logits(model, h[torch.arange(len(part), device=device), last], letter_ids)
        probs.append(lg.cpu())
        del cache, h
    lg = torch.cat(probs)
    out_p = []
    for (key, _, order), row in zip(qs, lg):
        n = len(order)
        p = torch.softmax(row[:n], 0).numpy()
        out_p.append(dict(zip(order, p)))
    return out_p, emb


@torch.no_grad()
def full_letters(model, proc, letter_ids, image, mod, q, order, device):
    msgs = [{"role": "user", "content": [{"type": "image", "image": image},
                                         {"type": "text", "text": prompt_text(mod, q, order)}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[text], images=[image], return_tensors="pt").to(device)
    model.model.rope_deltas = None
    lg = letter_logits(model, model.model(**inp).last_hidden_state[:, -1], letter_ids)[0]
    return dict(zip(order, torch.softmax(lg[:len(order)], 0).cpu().numpy()))


def frames_for(mod):
    return sorted((s for s in screen.get_spec("cadsel").manifest() if s.modality == mod), key=lambda s: str(s.image))


def check(mod, n=3):
    device = torch.device("cuda")
    model, proc, letter_ids = load(mod, device)
    qs = questions(mod)
    pick = [qs[0], qs[4], qs[-1]]
    worst = 0.0
    for s in frames_for(mod)[:n]:
        img, _ = views(s)
        cached, _ = score_image(model, proc, letter_ids, img, mod, pick, device)
        for (key, q, order), c in zip(pick, cached):
            f = full_letters(model, proc, letter_ids, img, mod, q, order, device)
            d = max(abs(c[a] - f[a]) for a in order)
            worst = max(worst, d)
            print(f"{key}: cached {[round(float(c[a]), 3) for a in order]} full {[round(float(f[a]), 3) for a in order]}",
                  flush=True)
    print(f"max |cached - full| letter probability {worst:.4f}; peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
          flush=True)
    assert worst < 0.05


def summarise(probs, mod):
    """Per-image concept scores, cannot-tell shares and 4-way diagnosis probabilities from the prompt answers."""
    acc = defaultdict(list)
    for (key, _, _), p in zip(questions(mod), probs):
        acc[key[:2]].append(p)
    conc, ct = [], []
    for name in CONCEPTS[mod]:
        d = {pol: np.mean([[p["Yes"], p["No"], p["Cannot tell"]] for p in acc[(name, pol)]], 0) for pol in ("pos", "neg")}
        conc.append(0.5 * ((d["pos"][0] - d["pos"][1]) - (d["neg"][0] - d["neg"][1])))
        ct.append(0.5 * (d["pos"][2] + d["neg"][2]))
    dx = np.mean([[p[a] for a in DX] for p in acc[("dx", "dx")]], 0)
    return np.array(conc), np.array(ct), dx


def score(mod):
    path = OUT / f"vlm_{mod.lower()}_frames.npz"
    if path.exists():
        return
    device = torch.device("cuda")
    model, proc, letter_ids = load(mod, device)
    qs = questions(mod)
    blank = Image.new("RGB", (MAX_SIDE, MAX_SIDE), (128, 128, 128))
    bp, _ = score_image(model, proc, letter_ids, blank, mod, qs, device)
    bconc, bct, bdx = summarise(bp, mod)
    rows = dict(patient=[], image=[], conc=[], ct=[], dx=[], emb=[], conc_bg=[], ct_bg=[], dx_bg=[])
    frames = frames_for(mod)
    part = OUT / f"vlm_{mod.lower()}_partial.pkl"     # resume point (frames are in a fixed sorted order)
    if part.exists():
        with open(part, "rb") as fh:
            rows = pickle.load(fh)
        assert rows["image"] == [str(s.image) for s in frames[:len(rows["image"])]], "partial file order mismatch"
        print(f"{mod}: resuming after {len(rows['image'])} frames", flush=True)
    start = len(rows["image"])
    t0 = time.time()
    for i, s in enumerate(frames):
        if i < start:
            continue
        img, bg = views(s)
        p, emb = score_image(model, proc, letter_ids, img, mod, qs, device)
        c, ct, dx = summarise(p, mod)
        pb, _ = score_image(model, proc, letter_ids, bg, mod, qs, device)
        cb, ctb, dxb = summarise(pb, mod)
        for k, v in (("patient", s.patient_key), ("image", str(s.image)), ("conc", c), ("ct", ct), ("dx", dx),
                     ("emb", emb.astype(np.float16)), ("conc_bg", cb), ("ct_bg", ctb), ("dx_bg", dxb)):
            rows[k].append(v)
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            done = i + 1 - start
            print(f"{mod}: {i + 1}/{len(frames)} frames, {el:.0f}s (ETA {el / done * (len(frames) - i - 1) / 60:.0f} min)",
                  flush=True)
        if (i + 1) % 100 == 0:
            OUT.mkdir(parents=True, exist_ok=True)
            with open(part, "wb") as fh:
                pickle.dump(rows, fh)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.array(v) for k, v in rows.items()}, blank_conc=bconc, blank_ct=bct, blank_dx=bdx,
             concepts=np.array(list(CONCEPTS[mod])))
    part.unlink(missing_ok=True)
    print(f"saved {path} ({time.time() - t0:.0f}s); blank-image concept scores "
          + " ".join(f"{n} {v:+.2f}" for n, v in zip(CONCEPTS[mod], bconc)) + "; blank dx " + str(np.round(bdx, 3)),
          flush=True)


# ------------------------------------------------------------------------------------------ heads
def pmean(arr, patients):
    by = defaultdict(list)
    for i, p in enumerate(patients):
        by[str(p)].append(i)
    return {p: arr[idx].astype(np.float64).mean(0) for p, idx in by.items()}


def blocks(mod):
    e91 = importlib.import_module("experiments.src.91_cross_modal_alignment")
    e93 = importlib.import_module("experiments.src.93_wle_handcrafted")
    e74 = importlib.import_module("experiments.src.74_eus_echo_features")
    e106 = importlib.import_module("experiments.src.106_size_surface_interaction")
    e108 = importlib.import_module("experiments.src.108_concepts")
    with np.load(OUT / f"vlm_{mod.lower()}_frames.npz") as d:
        pats = d["patient"]
        vc, vcbg, emb, dx = (pmean(d[k], pats) for k in ("conc", "conc_bg", "emb", "dx"))
    with np.load(e91.cache_file("gutcore_vitl14")) as d:
        t = e91.patient_means(d[f"{mod}_feats"][:, 0].astype(np.float64), d[f"{mod}_patient"], d[f"{mod}_image"])
    hc8 = e108.load_block(mod.lower())
    if mod == "WLE":
        surf = e93.patient_features()
        hc = {k: np.concatenate([surf[k][e106.SURF], hc8[k]]) for k in surf if k in hc8}
    else:
        echo = e74.patient_features()
        hc = {k: np.concatenate([echo[k], hc8[k]]) for k in echo if k in hc8}
    cat = lambda *ds: {k: np.concatenate([d[k] for d in ds]) for k in ds[0] if all(k in d for d in ds)}  # noqa: E731
    return {"t": t, "t_vc": cat(t, vc), "t_vcbg": cat(t, vcbg), "t_hc": cat(t, hc), "t_hc_vc": cat(t, hc, vc),
            "vc": vc, "hc": hc, "vemb": emb}, dx


PANEL = [("t_vc", "t"), ("t_hc_vc", "t_hc"), ("vc", "hc"), ("t_vc", "t_vcbg")]


def heads():
    e98 = importlib.import_module("experiments.src.98_same_lesion_projector")
    e101 = importlib.import_module("experiments.src.101_eus_pooling_decision")
    meta = e49.load_metadata()
    scores, losses = [], []
    for mod in ("EUS", "WLE"):
        if not (OUT / f"vlm_{mod.lower()}_frames.npz").exists():
            print(f"{mod}: no VLM scores yet", flush=True)
            continue
        feats, dx = blocks(mod)
        for task in ("binary", "subtype"):
            n = len(screen.patient_classes(task))
            arms = list(feats)
            for seed in e54.SEEDS:
                if all((OUT / "vlm" / "oof" / f"{mod}_{a}__{task}__s{seed}.npz").exists() for a in arms):
                    continue
                rows = defaultdict(list)
                for fold, fit, select, test, labels, paired in screen.splits(task, seed):
                    ok = lambda k: all(k in feats[a] for a in arms)  # noqa: E731
                    f, s_, t_ = ([k for k in part if ok(k)] for part in (fit, select, test))
                    for a in arms:
                        _, p = e98.head(feats[a], f, s_, t_, labels, n, seed)
                        rows[a].extend(zip(t_, [fold] * len(t_), [labels[k] for k in t_], [k in paired for k in t_], p))
                for a, data in rows.items():
                    screen.save_oof(OUT / "vlm", f"{mod}_{a}", task, seed, data)
                print(f"{mod} {task} s{seed} done", flush=True)
            runs = {a: [screen.read_oof(OUT / "vlm" / "oof" / f"{mod}_{a}__{task}__s{s}.npz") for s in e54.SEEDS]
                    for a in arms}
            keys, y = runs["t"][0]["patient_key"], runs["t"][0]["y"]
            probs = {a: np.mean([r["probs"] for r in rs], 0) for a, rs in runs.items()}
            loss = {a: e101.nll(probs[a], y, is_log=False) for a in arms}
            rect = np.array([meta[k]["location"] == "rectum" for k in keys])
            for pop, mask in (("all", np.ones(len(keys), bool)), ("rectum", rect)):
                base = np.flatnonzero(mask)
                idx = base[e44.boot_indices(y[base], np.random.default_rng(0))]
                for a in arms:
                    scores.append(dict(modality=mod, task=task, population=pop, arm=a, n=len(base),
                                       log_loss=float(loss[a][base].mean()),
                                       bal=e44.bal_acc(y[base], probs[a][base].argmax(1), n)))
                panel = []
                for a, b in PANEL:
                    d = loss[a] - loss[b]
                    bs = d[idx].mean(1)
                    bal_bs = np.array([e44.bal_acc(y[r], probs[a][r].argmax(1), n) - e44.bal_acc(y[r], probs[b][r].argmax(1), n)
                                       for r in idx])
                    panel.append(dict(modality=mod, task=task, population=pop, arm=a, reference=b, n=len(base),
                                      d_log_loss=float(d[base].mean()), lo=float(np.percentile(bs, 2.5)),
                                      hi=float(np.percentile(bs, 97.5)), p=e101.boot_p(bs),
                                      d_bal=float(e44.bal_acc(y[base], probs[a][base].argmax(1), n)
                                                  - e44.bal_acc(y[base], probs[b][base].argmax(1), n)),
                                      p_bal=e101.boot_p(bal_bs)))
                hl, hb = e44.holm([r["p"] for r in panel]), e44.holm([r["p_bal"] for r in panel])
                for r, a1, a2 in zip(panel, hl, hb):
                    losses.append(dict(r, p_holm=a1, p_bal_holm=a2))
        # 8c zero-shot: 4-way diagnosis probabilities, patient mean; binary NET vs rest (descriptive)
        sub = {s.patient_key: s.subtype for s in screen.get_spec("cadsel").manifest()}
        keys = sorted(dx)
        y4 = np.array([0 if sub[k].startswith("NET") else ["Leiomyoma", "Lipoma", "NonNeoplasm"].index(sub[k]) + 1
                       for k in keys])
        P = np.stack([dx[k] for k in keys])
        scores.append(dict(modality=mod, task="zero_shot_4way", population="all", arm="vlm_dx", n=len(keys),
                           bal=e44.bal_acc(y4, P.argmax(1), 4),
                           auroc_net=float(e44.auroc((y4 != 0).astype(int), np.stack([P[:, 0], 1 - P[:, 0]], 1)))))
    e92.write(OUT / "vlm_scores.csv", scores)
    e92.write(OUT / "vlm_losses.csv", losses)
    for r in losses:
        print(f"  {r['modality']} {r['task']:7s} {r['population']:6s} {r['arm']:8s} - {r['reference']:7s} "
              f"log loss {r['d_log_loss']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] Holm {r['p_holm']:.3f}; "
              f"bal {r['d_bal']:+.3f} Holm {r['p_bal_holm']:.3f}", flush=True)
    for r in scores:
        print(r, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("check", "score", "heads"))
    p.add_argument("--modality", choices=("EUS", "WLE"))
    a = p.parse_args()
    if a.step == "check":
        check(a.modality)
    elif a.step == "score":
        score(a.modality)
    else:
        heads()


if __name__ == "__main__":
    main()
