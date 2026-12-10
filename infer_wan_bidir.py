import torch
from diffusers import AutoencoderKLWan, WanTransformer3DModel
from diffusers.utils import export_to_video
from safetensors.torch import load_file
from transformers import AutoTokenizer, UMT5EncoderModel


device = "cuda"
dtype = torch.bfloat16

base_model = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
rotated_transformer_path = "checkpoints/rotated_wan21-t2v-1.3b-it2000.safetensors"
prompt = "A cat walks on the grass, realistic style."
seed = 0
output_path = "result_wan_bidir.mp4"

# 4-step schedule of the distilled student (rectified flow, t in [0, 1])
t_list = [0.999, 0.937, 0.833, 0.624, 0.0]
latent_shape = (1, 16, 21, 60, 104)  # 81 frames, 480x832


@torch.no_grad()
def main():
    transformer = WanTransformer3DModel.from_pretrained(base_model, subfolder="transformer", torch_dtype=dtype)
    transformer.load_state_dict(load_file(rotated_transformer_path), strict=True)
    transformer.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(base_model, subfolder="tokenizer")
    text_encoder = UMT5EncoderModel.from_pretrained(base_model, subfolder="text_encoder", torch_dtype=dtype).to(device)
    text_inputs = tokenizer([prompt], padding="max_length", max_length=512, truncation=True,
                            add_special_tokens=True, return_attention_mask=True, return_tensors="pt").to(device)
    prompt_embeds = text_encoder(text_inputs.input_ids, text_inputs.attention_mask).last_hidden_state
    prompt_embeds[:, int(text_inputs.attention_mask.sum()):] = 0
    del text_encoder

    torch.manual_seed(seed)
    noise = torch.randn(latent_shape, device=device, dtype=dtype)
    x = t_list[0] * noise
    for t_cur, t_next in zip(t_list[:-1], t_list[1:]):
        timestep = torch.full((1,), 1000 * t_cur, device=device)
        flow = transformer(x, timestep, prompt_embeds, return_dict=False)[0]
        x0 = x - t_cur * flow
        if t_next > 0:
            eps = (x - (1 - t_cur) * x0) / t_cur
            x = (1 - t_next) * x0 + t_next * eps

    vae = AutoencoderKLWan.from_pretrained(base_model, subfolder="vae", torch_dtype=torch.float32).to(device)
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(device)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(device)
    video = vae.decode(x0.float() * std + mean, return_dict=False)[0].clamp(-1, 1)
    frames = ((video[0].permute(1, 2, 3, 0) + 1) / 2).cpu().numpy()

    export_to_video(list(frames), output_path, fps=16)
    print(f"saved to {output_path}")


if __name__ == "__main__":
    main()
