#!/usr/bin/env python3
"""Fetch the Needle 3 reference artifacts used by the MiCo port.

Downloads the published ``.cact`` archive together with the metadata the port
needs to stay reproducible: the model config, the SentencePiece tokenizer, and
optionally the half-precision master checkpoint and the prebuilt x86-64 engine
that the parity harness uses as an oracle.

Artifacts land in ``data/needle/`` (not tracked by git). Everything the C
runtime consumes is inside the archive itself, so a machine that only needs to
run or test the port can stop after the default download.

Usage::

    python examples/needle_fetch.py                  # config + cact + tokenizer
    python examples/needle_fetch.py --with-engine    # + prebuilt oracle engine
    python examples/needle_fetch.py --with-master    # + ~240 MB master ckpt
    python examples/needle_fetch.py --summary-only   # parse what is on disk
"""

import argparse
import collections
import json
import os
import struct
import sys
import urllib.error
import urllib.request

REPO = "Cactus-Compute/needle3"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/main"

DEST_DIR = os.path.join("data", "needle")

CORE_FILES = (
    "config.json",
    "needle3.cact",
    "tokenizer/tokenizer.model",
)
ENGINE_FILES = (
    "linux-x86_64/needle",
    "linux-x86_64/needle.h",
    "linux-x86_64/libneedle.a",
)
MASTER_FILES = ("checkpoints/needle3.safetensors",)

# --- .cact container --------------------------------------------------------

CACT_TAG = 0x05E12A84
CACT_TAG_NEEDLE2 = 0x05E12A83
CACT_HDR_FMT = "<48If"
CACT_HDR_BYTES = struct.calcsize(CACT_HDR_FMT)  # 196
CACT_REC_FMT = "<BBHIIIIQQII"
CACT_REC_BYTES = struct.calcsize(CACT_REC_FMT)  # 44
CACT_ALIGN = 64

DTYPE_FP16, DTYPE_FP32, DTYPE_CQ, DTYPE_RAW = 1, 2, 3, 4
DTYPE_NAMES = {DTYPE_FP16: "fp16", DTYPE_FP32: "fp32", DTYPE_CQ: "cq", DTYPE_RAW: "raw"}

# Header field order, matching needle/model/export.py::_pack_cact.
HDR_FIELDS = (
    "tag", "num_tensors", "cb_len", "kv_window", "kv_bits",
    "vocab_size", "out_vocab", "d_model", "num_heads", "num_kv_heads",
    "num_layers", "qk_head_dim", "v_head_dim", "max_seq_len", "hada_n",
    "mhc_lanes", "sliding_window", "global_mask_lo", "global_mask_hi",
    "qkv_conv_taps", "engram_slots", "engram_sub_dim", "num_engram_tables",
    "engram_conv_taps", "engram_conv_dilation", "engram_seed_heads",
    "num_engram_orders", "order0", "order1", "order2", "order3",
    "num_engram_sites", "site0", "site1", "site2", "site3", "site4", "site5",
    "site6", "site7", "site8", "site9", "site10", "site11", "site12",
    "site13", "site14", "site15", "rope_theta",
)


def read_header(path):
    """Parse the fixed 196-byte ``.cact`` header plus the codebook region."""
    with open(path, "rb") as fh:
        head = fh.read(CACT_HDR_BYTES)
        if len(head) < CACT_HDR_BYTES:
            raise ValueError(f"{path}: truncated header ({len(head)} bytes)")
        values = struct.unpack(CACT_HDR_FMT, head)
        if values[0] == CACT_TAG_NEEDLE2:
            raise ValueError(f"{path}: Needle 2 archive (tag 0x{CACT_TAG_NEEDLE2:08X})")
        if values[0] != CACT_TAG:
            raise ValueError(f"{path}: unexpected tag 0x{values[0]:08X}")
        hdr = dict(zip(HDR_FIELDS, values))
        codebooks = struct.unpack(f"<{hdr['cb_len']}f", fh.read(hdr["cb_len"] * 4))
    hdr["codebooks"] = codebooks
    hdr["directory_offset"] = CACT_HDR_BYTES + hdr["cb_len"] * 4
    return hdr


def read_directory(path, hdr=None):
    """Yield the positional tensor directory of a ``.cact`` archive."""
    hdr = hdr or read_header(path)
    with open(path, "rb") as fh:
        fh.seek(hdr["directory_offset"])
        raw = fh.read(hdr["num_tensors"] * CACT_REC_BYTES)
    if len(raw) != hdr["num_tensors"] * CACT_REC_BYTES:
        raise ValueError(f"{path}: truncated directory")
    records = []
    for i in range(hdr["num_tensors"]):
        (dtype, ndim, _pad, s0, s1, s2, s3,
         offset, nbytes, group, bits) = struct.unpack_from(
            CACT_REC_FMT, raw, i * CACT_REC_BYTES)
        records.append({
            "index": i,
            "dtype": dtype,
            "ndim": ndim,
            "shape": tuple(x for x in (s0, s1, s2, s3)[:ndim]),
            "offset": offset,
            "nbytes": nbytes,
            "group": group,
            "bits": bits,
        })
    return records


def cq_row_layout(shape, group, bits):
    """Return (out, in, in_pad, packed_row_bytes, norms_per_row) for a CQ matrix."""
    out, in_dim = shape[0], shape[1]
    in_pad = (in_dim + group - 1) // group * group
    return out, in_dim, in_pad, in_pad * bits // 8, in_pad // group


def summarize(path):
    """Print a human-readable budget for an archive."""
    hdr = read_header(path)
    records = read_directory(path, hdr)
    size = os.path.getsize(path)

    gmask = hdr["global_mask_lo"] | (hdr["global_mask_hi"] << 32)
    global_layers = [i for i in range(64) if gmask >> i & 1]
    orders = [hdr[f"order{i}"] for i in range(hdr["num_engram_orders"])]
    sites = [hdr[f"site{i}"] for i in range(hdr["num_engram_sites"])]

    print(f"== {path} ({size / 1e6:.2f} MB) ==")
    print(f"tag            0x{hdr['tag']:08X}")
    print(f"tensors        {hdr['num_tensors']}   codebooks {hdr['cb_len']} floats")
    print(f"geometry       vocab={hdr['vocab_size']} out_vocab={hdr['out_vocab']} "
          f"d_model={hdr['d_model']} layers={hdr['num_layers']}")
    print(f"attention      heads={hdr['num_heads']} kv_heads={hdr['num_kv_heads']} "
          f"qk_hd={hdr['qk_head_dim']} v_hd={hdr['v_head_dim']}")
    print(f"context        max_seq_len={hdr['max_seq_len']} sliding_window={hdr['sliding_window']} "
          f"global_layers={global_layers}")
    print(f"positional     rope_theta={hdr['rope_theta']} hada_n={hdr['hada_n']} "
          f"qkv_conv_taps={hdr['qkv_conv_taps']} mhc_lanes={hdr['mhc_lanes']}")
    print(f"engram         sites={sites} orders={orders} slots={hdr['engram_slots']} "
          f"sub_dim={hdr['engram_sub_dim']} tables={hdr['num_engram_tables']} "
          f"taps={hdr['engram_conv_taps']} dilation={hdr['engram_conv_dilation']} "
          f"seed_heads={hdr['engram_seed_heads']}")
    print(f"kv             kv_bits={hdr['kv_bits']} kv_window={hdr['kv_window']}")

    by_kind = collections.Counter()
    by_bits = collections.Counter()
    for r in records:
        by_kind[DTYPE_NAMES[r["dtype"]]] += r["nbytes"]
        if r["dtype"] == DTYPE_CQ:
            by_bits[r["bits"]] += r["nbytes"]
    print("bytes by dtype " + "  ".join(
        f"{k}={v / 1e6:.2f}MB" for k, v in sorted(by_kind.items())))
    print("bytes by CQ bits " + "  ".join(
        f"cq{k}={v / 1e6:.2f}MB" for k, v in sorted(by_bits.items())))

    bad = check_layout(hdr, records)
    if bad:
        print(f"!! layout problems: {len(bad)}")
        for line in bad[:10]:
            print("   " + line)
    else:
        print("layout         directory offsets, alignment and CQ row sizes OK")
    return hdr, records


def check_layout(hdr, records):
    """Verify the directory invariants the C runtime relies on."""
    problems = []
    pos = hdr["directory_offset"] + hdr["num_tensors"] * CACT_REC_BYTES
    for r in records:
        expected = (pos + CACT_ALIGN - 1) & ~(CACT_ALIGN - 1)
        if r["offset"] != expected:
            problems.append(f"tensor {r['index']}: offset {r['offset']} != {expected}")
        if r["offset"] % CACT_ALIGN:
            problems.append(f"tensor {r['index']}: offset {r['offset']} not 64-aligned")
        pos = r["offset"] + r["nbytes"]
        if r["dtype"] == DTYPE_CQ:
            if r["ndim"] != 2:
                problems.append(f"tensor {r['index']}: CQ ndim {r['ndim']} != 2")
                continue
            out, _in, in_pad, packed_row, norms = cq_row_layout(
                r["shape"], r["group"], r["bits"])
            expect = out * packed_row + out * norms * 2
            if r["nbytes"] != expect:
                problems.append(
                    f"tensor {r['index']}: CQ nbytes {r['nbytes']} != {expect} "
                    f"(shape={r['shape']} group={r['group']} bits={r['bits']})")
            if in_pad % 8:
                problems.append(f"tensor {r['index']}: in_pad {in_pad} not 8-aligned")
    return problems


# --- download ---------------------------------------------------------------


def download(relpath, dest_dir, token=None, force=False):
    """Fetch one repo file, resuming nothing and trusting size on disk."""
    target = os.path.join(dest_dir, relpath)
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    if os.path.exists(target) and not force and os.path.getsize(target) > 0:
        print(f"  have  {relpath} ({os.path.getsize(target) / 1e6:.2f} MB)")
        return target
    url = f"{BASE_URL}/{relpath}"
    request = urllib.request.Request(url)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    request.add_header("User-Agent", "mico-needle-port/1.0")
    print(f"  get   {relpath}")
    try:
        with urllib.request.urlopen(request, timeout=120) as response, \
                open(target, "wb") as fh:
            total = 0
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                total += len(chunk)
                if total % (64 << 20) < (1 << 20):
                    print(f"        {total / 1e6:.0f} MB", flush=True)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"failed to fetch {url}: {exc}") from exc
    print(f"  done  {relpath} ({os.path.getsize(target) / 1e6:.2f} MB)")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", default=DEST_DIR,
                        help=f"destination directory (default: {DEST_DIR})")
    parser.add_argument("--with-engine", action="store_true",
                        help="also fetch the prebuilt x86-64 oracle engine")
    parser.add_argument("--with-master", action="store_true",
                        help="also fetch checkpoints/needle3.safetensors (~240 MB)")
    parser.add_argument("--summary-only", action="store_true",
                        help="do not download; parse the archive already on disk")
    parser.add_argument("--force", action="store_true", help="re-download")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"),
                        help="HF token (default: $HF_TOKEN); repo is public")
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    cact_path = os.path.join(args.dest, "needle3.cact")

    if not args.summary_only:
        wanted = list(CORE_FILES)
        if args.with_engine:
            wanted += list(ENGINE_FILES)
        if args.with_master:
            wanted += list(MASTER_FILES)
        print(f"Fetching {len(wanted)} file(s) from {REPO} into {args.dest}/")
        for relpath in wanted:
            download(relpath, args.dest, token=args.token, force=args.force)

    config_path = os.path.join(args.dest, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as fh:
            config = json.load(fh)
        print(f"\nconfig.json     params={config.get('total_parameters')} "
              f"kv_window={config.get('kv_window')} "
              f"scheme={config.get('quantization', {}).get('scheme')}")

    if os.path.exists(cact_path):
        summarize(cact_path)
    elif not args.summary_only:
        print("no .cact on disk", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
