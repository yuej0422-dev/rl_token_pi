from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import os

# Check william-yue first
path = hf_hub_download("william-yue/pi05_base", "model.safetensors")
sd = load_file(path)
keys = sorted(sd.keys())
print(f"william-yue/pi05_base: {len(keys)} keys")
embed_keys = [k for k in keys if "embed_tokens" in k or "patch_embedding" in k or "position_embedding" in k]
for k in embed_keys:
    print(f"  {k}: {sd[k].shape}")

# Check lerobot/pi05_base
path2 = hf_hub_download("lerobot/pi05_base", "model.safetensors")
sd2 = load_file(path2)
keys2 = sorted(sd2.keys())
print(f"\nlerobot/pi05_base: {len(keys2)} keys")
embed_keys2 = [k for k in keys2 if "embed_tokens" in k or "patch_embedding" in k or "position_embedding" in k]
for k in embed_keys2:
    print(f"  {k}: {sd2[k].shape}")
