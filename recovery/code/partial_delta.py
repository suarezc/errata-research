"""partial_delta.py SRC NAME [alpha=1] [rank=0] [layers=a-b] [kinds=attn,mlp]: the stock checkpoint plus alpha times a part of
(SRC - stock), written as $WORK/ckpt-NAME. SRC is a checkpoint train.sh made ($WORK/ckpt-SRC). layers keeps the change in
those layers of the action expert only, kinds the change in its attention or MLP weights only, rank the leading singular
directions of each changed matrix. Nothing is trained.

  python partial_delta.py D100 w-attn kinds=attn
  python partial_delta.py D100 w-Llo layers=0-5
  python partial_delta.py D100 w-a50 alpha=0.5
"""
import sys, os, shutil, re, json, torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
src, name = sys.argv[1], sys.argv[2]; o = dict(x.split("=") for x in sys.argv[3:])
alpha = float(o.get("alpha", 1)); rank = int(o.get("rank", 0)); lay = o.get("layers"); kinds = o.get("kinds")
R = os.environ.get("WORK", "work")
S = hf_hub_download("lerobot/smolvla_libero", "model.safetensors")
a = load_file(S); b = load_file(f"{R}/ckpt-{src}/pretrained_model/model.safetensors")
out = {}; kept = dropped = 0.0; nk = 0
for k in b:
    x, y = a[k].float(), b[k].float(); d = y - x; e = d.norm().item() ** 2
    if e == 0: out[k] = b[k]; continue
    keep = True
    m = re.search(r"lm_expert\.layers\.(\d+)\.(.*)", k)
    if lay:
        lo, hi = map(int, lay.split("-")); keep = bool(m) and lo <= int(m.group(1)) <= hi
    if keep and kinds and m:
        kind = "mlp" if "mlp" in m.group(2) else "attn" if "attn" in m.group(2) else "norm"
        keep = kind in kinds.split(",")
    if not keep: d = torch.zeros_like(d)
    elif rank and d.dim() == 2:
        U, s, V = torch.linalg.svd(d, full_matrices=False); d = (U[:, :rank] * s[:rank]) @ V[:rank]
    kept += d.norm().item() ** 2; dropped += e; nk += keep
    out[k] = (x + alpha * d).to(b[k].dtype)
dst = f"{R}/ckpt-{name}/pretrained_model"; os.makedirs(dst, exist_ok=True)
for f in os.listdir(f"{R}/ckpt-{src}/pretrained_model"):
    if f != "model.safetensors": shutil.copy(f"{R}/ckpt-{src}/pretrained_model/{f}", dst)
save_file(out, f"{dst}/model.safetensors")
print(json.dumps(dict(name=name, src=src, alpha=alpha, rank=rank, layers=lay, kinds=kinds, tensors_kept=nk, share_of_change_norm=round((kept / dropped) ** .5, 4))))
