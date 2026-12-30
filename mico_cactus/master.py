"""Needle 3 Flax safetensors -> PyTorch -> deployment CQ.

The checkpoint supplies *all* learned parameters, including the confidence head.
The corresponding full .cact supplies geometry, the Hadamard permutations, head
manifest, codebooks and RAW tokenizer. Never fill missing weights from decoded CQ.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import replace
from numbers import Integral
from pathlib import Path

import numpy as np
import torch

from MiCoCact import CQ, CactArchive, CactIndex, tensor_names
from MiCoCQ import codebooks_blob
from MiCoNeedleGen import export_cact
from models.Needle import NeedleConfig, SimpleAttentionNetwork, engram_geometry, ladder_layer_indices


def _archive_config(archive: CactArchive) -> NeedleConfig:
    if not isinstance(archive, CactArchive) or archive.head_codes != (2,):
        raise ValueError("expected a full Needle 3 CactArchive with a confidence head")
    problems = archive.check()
    if problems:
        raise ValueError(problems[0])
    CactIndex(archive.raw, validate_tokenizer=True)
    if not np.array_equal(archive.codebooks, codebooks_blob()):
        raise ValueError("expected the standard Needle 3 CQ codebooks")
    cfg = NeedleConfig.from_cact(archive.config)
    _, cfg.pad_token_id = struct.unpack_from("<II", archive.blob("tokenizer"))
    gain = archive.record("confidence_head.gain")["shape"]
    query = archive.record("confidence_head.query")["shape"]
    if len(gain) != 2 or len(query) != 2:
        raise ValueError("invalid confidence head geometry")
    k, q, rows, d = gain[1], query[0], cfg.num_layers + 1, cfg.d_model
    shapes = {"probes": (rows * k, d), "gain": (rows, k), "query": (q, d),
              "row_bias": (q, rows, k), "proj": (1, q * d), "bias": (1,)}
    for name, shape in shapes.items():
        if archive.record("confidence_head." + name)["shape"] != shape:
            raise ValueError(f"invalid confidence_head.{name} shape; expected {shape}")
    cfg.confidence_probes, cfg.confidence_queries = k, q
    return cfg


def _check_metadata(handle, cfg: NeedleConfig) -> None:
    metadata = handle.metadata() or {}
    if metadata.get("format_version") != "2":
        raise ValueError("expected Needle 3 safetensors format_version 2")
    saved = json.loads(metadata.get("config", "null"))
    required = {"vocab_size", "d_model", "num_layers", "num_heads", "num_kv_heads",
                "qk_head_dim", "v_head_dim", "max_seq_len", "engram_layers", "global_layers"}
    if not isinstance(saved, dict) or not required.issubset(saved):
        raise ValueError("missing or incomplete Needle 3 safetensors config")
    if saved.get("ladder_widths"):
        raise ValueError("width-sliced checkpoints are not supported")

    # The released checkpoint omits defaults such as RoPE theta and Engram
    # orders. Its dtype is the JAX compute type, not the stored parameter dtype.
    fields = {k: saved[k] for k in vars(cfg) if k != "dtype" and k in saved}
    for key, value in fields.items():
        expected = getattr(cfg, key)
        if isinstance(expected, tuple):
            if not isinstance(value, list) or any(type(i) is not int for i in value):
                raise ValueError(f"checkpoint config {key} must be an integer list")
        elif isinstance(expected, int) and type(value) is not int:
            raise ValueError(f"checkpoint config {key} must be an integer")
    checkpoint = NeedleConfig(**fields)
    checkpoint.engram_heads = engram_geometry(checkpoint)[1]
    checkpoint.engram_conv_dilation = (checkpoint.engram_conv_dilation
                                       or max(checkpoint.engram_orders, default=0))
    for key, expected in vars(cfg).items():
        actual = getattr(checkpoint, key)
        if actual != expected:
            raise ValueError(f"checkpoint config {key}={actual!r} != archive {expected!r}")


def _parameter_map(cfg: NeedleConfig) -> dict[str, str]:
    """Flattened Flax leaves -> PyTorch keys. {i} splits a scanned layer axis."""
    names = {
        "embedding/embedding": "embedding.weight",
        "stack/final_norm/scale": "final_norm.scale",
        "confidence_head/proj/kernel": "heads.confidence_head.proj.weight",
        "confidence_head/proj/bias": "heads.confidence_head.proj.bias",
    }
    for name in ("probes", "gain", "query", "row_bias"):
        names[f"confidence_head/{name}"] = f"heads.confidence_head.{name}"
    for site in range(len(cfg.engram_layers)):
        for name in ("embedding", "taps"):
            names[f"engrams_{site}/{name}"] = f"engrams.{site}.{name}"
        for name in ("key_proj", "value_proj"):
            names[f"engrams_{site}/{name}/kernel"] = f"engrams.{site}.{name}.weight"
    for key in ("pre", "post", "res"):
        for part in ("a", "b", "phi"):
            dest = f"layers.{{i}}.mhc.{part}_{key}"
            names[f"stack/mhc_{part}_{key}"] = dest + (".weight" if part == "phi" else "")

    block = {"ZCRMSNorm_0/scale": "norm_in.scale", "attn_gate": "attn_gate",
             "post_attn_norm/scale": "post_norm.scale", "pre_hada_norm/scale": "pre_hada.scale"}
    for name in ("q", "k", "v", "gate", "out"):
        block[f"self_attn/{name}_proj/kernel"] = f"self_attn.{name}_proj.weight"
    for name in ("q", "k"):
        block[f"self_attn/{name}_norm/scale"] = f"self_attn.{name}_norm.scale"
    if cfg.qkv_conv_taps:
        for name in ("q", "k", "v"):
            block[f"self_attn/{name}_taps"] = f"self_attn.{name}_taps"
    for name in ("d1", "d2", "b2", "d3", "d4", "w1a", "w1b", "w2a", "w2b", "w3a", "w3b",
                 "cond_v", "cond_u"):
        block[f"hadamard_mlp/{name}"] = f"hadamard_mlp.{name}"
    for key, name in block.items():
        names["stack/layers/block/" + key] = "layers.{i}." + name
    return names


def _load_parameters(handle, model: SimpleAttentionNetwork) -> None:
    names = _parameter_map(model.config)
    keys = set(handle.keys())
    if keys != names.keys():
        raise ValueError(f"checkpoint keys: missing={sorted(names.keys() - keys)}, "
                         f"unexpected={sorted(keys - names.keys())}")
    state = {}
    for key, name in names.items():
        tensor = handle.get_tensor(key)
        if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"{key}: unsupported checkpoint dtype {tensor.dtype}")
        stacked = "{i}" in name
        scalar = key.endswith("/attn_gate") or key.startswith("stack/mhc_a_")
        transpose = key.endswith("/kernel") or key.startswith("stack/mhc_phi_")
        shape = () if scalar else tuple(model.get_parameter(name.format(i=0)).shape)
        if transpose:
            shape = shape[::-1]  # Flax [in, out], torch.nn.Linear [out, in]
        if stacked:
            shape = (len(model.layers), *shape)
        if tensor.shape != shape:
            raise ValueError(f"{key}: expected shape {shape}, got {tuple(tensor.shape)}")
        if transpose:
            tensor = tensor.transpose(-1, -2)
        if scalar:
            tensor = tensor.unsqueeze(-1)
        if stacked:
            state.update((name.format(i=i), layer) for i, layer in enumerate(tensor))
        else:
            state[name] = tensor
    model.load_state_dict(state, strict=True)


def load_master(path, archive: CactArchive) -> SimpleAttentionNetwork:
    """Load all Needle 3 parameters as float32 on CPU, with no CQ decoding."""
    from safetensors import safe_open

    path = Path(path)
    if path.suffix != ".safetensors":
        raise ValueError("expected a .safetensors checkpoint")
    cfg = _archive_config(archive)
    with safe_open(str(path), framework="pt", device="cpu") as handle, torch.device("cpu"):
        _check_metadata(handle, cfg)
        model = SimpleAttentionNetwork(cfg).float()
        _load_parameters(handle, model)
    for key in ("hada_p1", "hada_p2"):
        perm = archive.f32(key)
        if not np.array_equal(np.sort(perm), np.arange(cfg.hada_n)):
            raise ValueError(f"invalid {key} permutation")
        model.get_buffer(key).copy_(torch.tensor(perm, dtype=torch.long))
    model.check_finite()
    model._archive_out_vocab = archive.header["out_vocab"]
    model._master_archive_sha256 = hashlib.sha256(archive.raw).digest()
    model._master_path = path.resolve()
    return model.eval()


def export_master(model: SimpleAttentionNetwork, source: CactArchive, path, *, depth, bits) -> dict:
    """Export a ladder rung with exact physical CQ2/CQ4 widths in *output* names."""
    if (not isinstance(source, CactArchive)
            or getattr(model, "_master_archive_sha256", None) != hashlib.sha256(source.raw).digest()
            or model.config != _archive_config(source)):
        raise ValueError("expected a load_master model and its matching full source archive")
    if not isinstance(depth, Integral):
        raise ValueError("expected an integer ladder depth")
    keep = ladder_layer_indices(model.config, int(depth))
    sites = tuple(keep.index(i) for i in source.config.engram_sites if i in keep)
    rung = replace(source.config, num_layers=len(keep), engram_sites=sites)
    required = {n for n in tensor_names(rung, source.head_codes) if source.record(n)["dtype"] == CQ}
    if not isinstance(bits, dict) or bits.keys() != required:
        raise ValueError("expected exactly the physical CQ tensor names of the selected rung")
    if any(not isinstance(b, Integral) or b not in (2, 4) for b in bits.values()):
        raise ValueError("expected integer CQ widths 2 or 4")
    out = Path(path)
    if out.exists() and (out.samefile(source.path) or out.samefile(model._master_path)):
        raise ValueError("refusing to overwrite a source archive or checkpoint")
    with np.errstate(over="raise", invalid="raise"):
        return export_cact(model, path, depth=int(depth), per_tensor_bits=bits,
                           source_archive=source, cq_mode="master")
