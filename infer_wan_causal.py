import os
import sys

import torch
from einops import rearrange
from omegaconf import OmegaConf
from safetensors.torch import load_file
from torchvision.io import write_video


device = "cuda"
dtype = torch.bfloat16

# Causal-Forcing checkout with wan_models/Wan2.1-T2V-1.3B (https://github.com/thu-ml/Causal-Forcing)
causal_forcing_root = "Causal-Forcing"
rotated_generator_path = "checkpoints/rotated_wan21-t2v-1.3b-causal-14Bteacher-it3000.safetensors"
prompt = "A cat walks on the grass, realistic style."
seed = 0
output_path = "result_wan_causal.mp4"

# 4-step chunkwise student: 3 latent frames per block, KV-cached streaming
config = OmegaConf.create({
    "denoising_step_list": [1000, 750, 500, 250],
    "warp_denoising_step": True,
    "num_frame_per_block": 3,
    "independent_first_frame": False,
    "context_noise": 0,
    "model_kwargs": {"timestep_shift": 5.0, "model_name": "Wan2.1-T2V-1.3B"},
})
latent_shape = (1, 21, 16, 60, 104)  # 81 frames, 480x832


@torch.no_grad()
def main():
    rotated_path = os.path.abspath(rotated_generator_path)
    out_path = os.path.abspath(output_path)
    os.chdir(causal_forcing_root)
    sys.path.insert(0, os.getcwd())
    from pipeline import CausalInferencePipeline

    pipeline = CausalInferencePipeline(config, device=device)
    pipeline.generator.load_state_dict(load_file(rotated_path), strict=True)
    pipeline = pipeline.to(device=device, dtype=dtype)

    torch.manual_seed(seed)
    noise = torch.randn(latent_shape, generator=torch.Generator().manual_seed(seed)).to(device=device, dtype=dtype)
    video = pipeline.inference(noise=noise, text_prompts=[prompt], return_latents=False)
    video = (255.0 * rearrange(video, "b t c h w -> b t h w c")).clamp(0, 255).to(torch.uint8).cpu()

    write_video(out_path, video[0], fps=16)
    print(f"saved to {out_path}")


if __name__ == "__main__":
    main()
