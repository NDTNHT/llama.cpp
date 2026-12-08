"""Export phase_b LoopedAdapterV2.1 and Core/Router LoRA as a GGUF adapter."""
from __future__ import annotations
import argparse
import struct
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = ROOT / "checkpoints" / "phase_b_v21" / "ckpt_best.pt"
CORE_LAYERS = tuple(range(16, 28))
MIXER_LAYERS = (19, 23, 27)
GDN_V_HEAD_FWD_PERM = tuple(2*i for i in range(16)) + tuple(2*i+1 for i in range(16))
ALIGN = 32


def align_up(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def permute_v_rows_to_gguf(t):
    """Gather HF rows into the GGUF [0,2,...,30,1,3,...,31] head order."""
    if t.ndim < 1 or t.shape[0] % 32:
        raise ValueError(f"invalid GDN row shape: {tuple(t.shape)}")
    x = t.reshape(32, t.shape[0] // 32, *t.shape[1:])
    return x.index_select(0, torch.tensor(GDN_V_HEAD_FWD_PERM, device=t.device)).reshape_as(t).contiguous()


def permute_v_cols_to_gguf(t):
    """Gather HF V-head input columns into GGUF head order."""
    if t.ndim != 2 or t.shape[1] % 32:
        raise ValueError(f"invalid GDN column shape: {tuple(t.shape)}")
    x = t.reshape(t.shape[0], 32, t.shape[1] // 32)
    return x.index_select(1, torch.tensor(GDN_V_HEAD_FWD_PERM, device=t.device)).reshape_as(t).contiguous()


def cpu_f32(t, name):
    t = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if t.numel() == 0 or not torch.isfinite(t).all().item():
        raise ValueError(f"{name}: empty or non-finite tensor")
    return t


def adapter_tensors(state):
    required = ("norm_curr.weight", "norm_anchor.weight", "down_curr.weight", "down_anchor.weight", "up_proj.weight", "g_state", "g_mix")
    missing = [k for k in required if k not in state]
    if missing:
        raise KeyError(f"missing adapter tensors: {missing}")
    if tuple(state["norm_curr.weight"].shape) != (4, 2048) or tuple(state["norm_anchor.weight"].shape) != (4, 2048):
        raise ValueError("norm tensors must be [4,2048], flattened as four contiguous streams")
    rank = int(state["down_curr.weight"].shape[0])
    for k in ("down_curr.weight", "down_anchor.weight"):
        if tuple(state[k].shape) != (rank, 8192):
            raise ValueError(f"{k} shape {tuple(state[k].shape)} != {(rank, 8192)}")
    if tuple(state["up_proj.weight"].shape) != (8192, rank):
        raise ValueError("up_proj.weight must be [8192,rank]")
    for k in ("g_state", "g_mix"):
        if len(state[k].shape) != 3 or tuple(state[k].shape[1:]) != (4, 1) or state[k].shape[0] < 2:
            raise ValueError(f"{k} must retain [max_passes>=2,4,1], got {tuple(state[k].shape)}")
    out = {f"looped_adapter.{k}": cpu_f32(state[k], k) for k in required}
    for il in MIXER_LAYERS:
        prefix = f"cross_pass_mixers.{il}."
        for k in ("norm_curr.weight", "norm_prev.weight", "down_curr.weight", "down_prev.weight", "up_proj.weight", "gamma"):
            src = prefix + k
            if src not in state:
                raise KeyError(f"missing mixer tensor {src}")
            t = state[src]
            want = (4, 2048) if k.startswith("norm_") else (rank, 8192) if k in ("down_curr.weight", "down_prev.weight") else (8192, rank) if k == "up_proj.weight" else (4, 1)
            if tuple(t.shape) != want:
                raise ValueError(f"{src} shape {tuple(t.shape)} != {want}")
            out[f"looped_adapter.mixers.{il}.{k}"] = cpu_f32(t, src)
    return out


def projection_map(il):
    p = f"layers.{il}.inner."
    if il in MIXER_LAYERS:
        proj = (("self_attn.q_proj", "attn_q", ""), ("self_attn.k_proj", "attn_k", ""), ("self_attn.v_proj", "attn_v", ""), ("self_attn.o_proj", "attn_output", ""))
    else:
        proj = (("linear_attn.in_proj_qkv", "attn_qkv", "qkv"), ("linear_attn.in_proj_z", "attn_gate", "rows"), ("linear_attn.out_proj", "ssm_out", "cols"))
    common = (("mlp.shared_expert.gate_proj", "ffn_gate_shexp", "core"), ("mlp.shared_expert.up_proj", "ffn_up_shexp", "core"), ("mlp.shared_expert.down_proj", "ffn_down_shexp", "core"), ("mlp.gate", "ffn_gate_inp", "router"))
    return tuple((p + src, dst, kind) for src, dst, kind in proj) + tuple((p + src, dst, kind) for src, dst, kind in common)


def lora_tensors(state):
    out, expected = {}, set()
    for il in CORE_LAYERS:
        for src, dst, transform in projection_map(il):
            ak, bk = src + ".lora_A", src + ".lora_B"
            expected.update((ak, bk))
            if ak not in state or bk not in state:
                raise KeyError(f"missing LoRA pair {src}")
            a, b = cpu_f32(state[ak], ak), cpu_f32(state[bk], bk)
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
                raise ValueError(f"invalid A/B disk orientation for {src}: A={tuple(a.shape)} B={tuple(b.shape)}")
            rank = int(a.shape[0])
            if transform == "router":
                if rank != 8: raise ValueError(f"router rank must be 8 at {src}, got {rank}")
                scale = 16.0 / rank
            else:
                if rank != 16: raise ValueError(f"core rank must be 16 at {src}, got {rank}")
                scale = 32.0 / rank
            if transform == "qkv":
                if b.shape[0] != 8192: raise ValueError(f"unexpected qkv lora_B shape {tuple(b.shape)}")
                b = torch.cat((b[:4096], permute_v_rows_to_gguf(b[4096:])), dim=0)
            elif transform == "rows":
                if b.shape[0] != 4096: raise ValueError(f"unexpected in_proj_z lora_B shape {tuple(b.shape)}")
                b = permute_v_rows_to_gguf(b)
            elif transform == "cols":
                if a.shape[1] != 4096: raise ValueError(f"unexpected out_proj lora_A shape {tuple(a.shape)}")
                a = permute_v_cols_to_gguf(a)
            out[f"blk.{il}.{dst}.weight.lora_a"] = a.contiguous()
            out[f"blk.{il}.{dst}.weight.lora_b"] = (b * scale).contiguous()
    missing, extra = sorted(expected - set(state)), sorted(set(state) - expected)
    if missing or extra:
        raise ValueError(f"unexpected LoRA key set: missing={missing[:5]} extra={extra[:5]}")
    return out


def build_tensors(ckpt):
    state = ckpt.get("adapter_state")
    lora = ckpt.get("lora_state")
    if state is None or lora is None: raise KeyError("checkpoint needs adapter_state and lora_state")
    values = adapter_tensors(state)
    values.update(lora_tensors(lora))
    return {k: (list(v.shape), v.contiguous()) for k, v in values.items()}


def encstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def encode_kv(metadata):
    out = bytearray()
    for key, (kind, value) in metadata.items():
        out += encstr(key)
        if kind == "str": out += struct.pack("<I", 8) + encstr(str(value))
        elif kind == "u32": out += struct.pack("<II", 4, int(value))
        elif kind == "f32": out += struct.pack("<If", 6, float(value))
        elif kind == "bool": out += struct.pack("<IB", 7, bool(value))
        else: raise ValueError(f"unsupported GGUF metadata type {kind} for {key}")
    return bytes(out)


def write_gguf(path, tensors, metadata):
    if not tensors: raise ValueError("refusing to write empty GGUF")
    names = sorted(tensors)
    kv = encode_kv(metadata)
    blobs, offsets, cursor = {}, {}, 0
    for name in names:
        dims, t = tensors[name]
        t = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if list(t.shape) != list(dims) or not dims or any(d <= 0 for d in dims):
            raise ValueError(f"invalid tensor shape for {name}: {dims}, {tuple(t.shape)}")
        blobs[name] = t.numpy().astype("<f4", copy=False).tobytes(order="C")
        cursor = align_up(cursor)
        offsets[name] = cursor  # Per GGUF v3: offsets are relative to aligned data section.
        cursor += len(blobs[name])
    infos = bytearray()
    for name in names:
        dims = list(reversed([int(x) for x in tensors[name][0]]))
        infos += encstr(name) + struct.pack("<I", len(dims))
        for d in dims: infos += struct.pack("<Q", d)
        infos += struct.pack("<IQ", 0, offsets[name])  # GGML_TYPE_F32
    data_start = align_up(24 + len(kv) + len(infos))
    out = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(names), len(metadata))) + kv + infos
    out += b"\x00" * (data_start - len(out))
    for name in names:
        relative = len(out) - data_start
        if relative > offsets[name]: raise AssertionError(f"bad offset for {name}")
        out += b"\x00" * (offsets[name] - relative) + blobs[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    return path


def export_checkpoint(ckpt_path, out_path):
    tensors = build_tensors(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    meta = {
        "general.architecture": ("str", "qwen4exp_loop"), "general.name": ("str", "LoopedAdapterV2.1 phase_b"),
        "general.type": ("str", "adapter"), "general.alignment": ("u32", ALIGN), "adapter.type": ("str", "lora"),
        "adapter.lora.alpha": ("f32", 0.0), "adapter.looped.version": ("u32", 21),
        "adapter.looped.core_start": ("u32", 16), "adapter.looped.core_end": ("u32", 28),
        "adapter.looped.pass_count": ("u32", 2), "adapter.looped.eps": ("f32", 1e-6),
    }
    write_gguf(out_path, tensors, meta)
    return len(tensors), sum(t.numel() for _, t in tensors.values())


def main():
    p = argparse.ArgumentParser(description="Export phase_b LoopedAdapterV2.1 checkpoint to GGUF")
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    out = a.out or a.ckpt.with_name("phase_b_v21_adapter.gguf")
    count, elems = export_checkpoint(a.ckpt, out)
    print(f"Wrote {count} F32 tensors ({elems:,} elements): {out}")
    print("LoRA layout: A=[rank,input], B=[output,rank]; alpha/rank is baked into B and GGUF alpha=0.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
