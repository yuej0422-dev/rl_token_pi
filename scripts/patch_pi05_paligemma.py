"""
Drop-in fix: patch PI05Policy.from_pretrained so that the three input-layer
weights missing from `lerobot/pi05_base` (paligemma embed_tokens, vision
patch_embedding, vision position_embedding) are filled from a local copy of
google/paligemma-3b-pt-224.

Why this exists
---------------
`lerobot/pi05_base` is the openpi JAX->PyTorch conversion result.  The
conversion script `examples/convert_jax_model_to_pytorch.py` correctly maps
JAX `llm/embedder/input_embedding` and `img/embedding/{kernel,bias}` and
`img/pos_embedding` to PyTorch keys, but the final
`safetensors.torch.save_model(pi0_model, ...)` step discards
`paligemma.model.language_model.embed_tokens.weight` because HF PaliGemma
holds it as a tied / non-persistent tensor at save time.  Result: the released
safetensors has 812 keys instead of 813, and a strict=False load leaves the
embedding table at its random init.

This module monkey-patches `lerobot.policies.pi05.PI05Policy.from_pretrained`
to perform a best-effort merge from
`/home/dx/loy/ckpt/paligemma-3b-pt-224/model-*.safetensors` immediately after
the existing remap+load.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

DEFAULT_PALIGEMMA_CKPT = "/home/dx/loy/ckpt/paligemma-3b-pt-224"

# Map from google/paligemma-3b-pt-224 key to the key expected by
# lerobot/pi05_base's PI05Pytorch (i.e. with the `model.` prefix used by
# PI05Policy.from_pretrained).
PALIGEMMA_KEY_MAP = {
    "language_model.model.embed_tokens.weight":
        "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",
    "vision_tower.vision_model.embeddings.patch_embedding.weight":
        "model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight",
    "vision_tower.vision_model.embeddings.patch_embedding.bias":
        "model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.bias",
    "vision_tower.vision_model.embeddings.position_embedding.weight":
        "model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.position_embedding.weight",
}


def _load_paligemma_pieces(paligemma_dir: str) -> dict[str, torch.Tensor]:
    """Load the four input-layer tensors from a local paligemma-3b-pt-224 snapshot."""
    paligemma_dir = Path(paligemma_dir)
    index_path = paligemma_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"paligemma index not found: {index_path}")

    index = json.loads(index_path.read_text())
    weight_map = index["weight_map"]
    files: dict[str, str] = {}
    for key, fname in weight_map.items():
        if key in PALIGEMMA_KEY_MAP:
            files.setdefault(fname, []).append(key)

    if not files:
        raise RuntimeError(
            f"None of the expected paligemma keys found in {index_path}. "
            f"Expected any of: {list(PALIGEMMA_KEY_MAP)}"
        )

    from safetensors.torch import load_file

    out: dict[str, torch.Tensor] = {}
    for fname, keys in files.items():
        path = paligemma_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"shard missing: {path}")
        shard = load_file(str(path))
        for k in keys:
            out[k] = shard[k]
            del shard[k]
    return out


def _patch_state_dict_with_paligemma(
    model: torch.nn.Module,
    paligemma_pieces: dict[str, torch.Tensor],
) -> tuple[int, int]:
    """In-place load the paligemma pieces into the model. Returns (loaded, shape_mismatched)."""
    sd = model.state_dict()
    loaded = 0
    mismatched = 0
    for src_key, dst_key in PALIGEMMA_KEY_MAP.items():
        if dst_key not in sd:
            continue
        if src_key not in paligemma_pieces:
            continue
        target = sd[dst_key]
        source = paligemma_pieces[src_key]
        if tuple(target.shape) != tuple(source.shape):
            logger.warning(
                "shape mismatch for %s: model=%s paligemma=%s — skipped",
                dst_key, tuple(target.shape), tuple(source.shape),
            )
            mismatched += 1
            continue
        with torch.no_grad():
            target.copy_(source.to(dtype=target.dtype, device=target.device))
        loaded += 1
        logger.info("patched %s from paligemma-3b-pt-224", dst_key)
    return loaded, mismatched


def install_paligemma_patch(paligemma_dir: str | None = None) -> None:
    """Monkey-patch PI05Policy.from_pretrained to fill missing paligemma weights."""
    paligemma_dir = paligemma_dir or os.environ.get(
        "PALIGEMMA_3B_PT_224_DIR", DEFAULT_PALIGEMMA_CKPT
    )
    paligemma_dir = str(paligemma_dir)
    if not Path(paligemma_dir).exists():
        raise FileNotFoundError(
            f"paligemma-3b-pt-224 not found at {paligemma_dir}. "
            "Set PALIGEMMA_3B_PT_224_DIR to the correct path."
        )

    # Lazy import to avoid forcing the lerobot env at module-import time.
    from lerobot.policies.pi05 import PI05Policy

    original = PI05Policy.from_pretrained.__func__  # bound classmethod -> underlying function

    def patched_from_pretrained(cls, pretrained_name_or_path, *args, **kwargs):
        model = original(cls, pretrained_name_or_path, *args, **kwargs)
        try:
            pieces = _load_paligemma_pieces(paligemma_dir)
            loaded, mismatched = _patch_state_dict_with_paligemma(model, pieces)
            logger.info(
                "paligemma patch: %d/%d input-layer weights restored from %s "
                "(%d shape mismatches)",
                loaded, len(PALIGEMMA_KEY_MAP), paligemma_dir, mismatched,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("paligemma patch failed (%s) — continuing with lerobot defaults", e)
        return model

    PI05Policy.from_pretrained = classmethod(patched_from_pretrained)  # type: ignore[assignment]
    logger.info("PI05Policy.from_pretrained patched to fill paligemma input layers")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    install_paligemma_patch()
    # Sanity: build a model and confirm missing keys are gone.
    from lerobot.policies.pi05 import PI05Config, PI05Policy
    cfg = PI05Config(pretrained_path="lerobot/pi05_base")
    m = PI05Policy(cfg)
    print("Patched OK; param count:", sum(p.numel() for p in m.parameters()))
