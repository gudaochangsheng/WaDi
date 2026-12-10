import glob

import torch
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig
from diffsynth.utils.data.audio_video import write_video_audio


rotated_transformer_dir = "checkpoints/MiniMax-H3/FL2VA/transformer"
prompt = "A girl is very happy, she is speaking in english: \"I enjoy working with WaDi, it's a perfect framework.\""
height, width = 544, 960
num_frames = 124
seed = 42
output_path = "result_h3.mp4"

vram_config = {
    "offload_dtype": torch.bfloat16,
    "offload_device": "cpu",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16,
    "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
}


def main():
    pipe = MiniMaxH3Pipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(model_id="MiniMax/MiniMax-H3", origin_file_pattern="FL2VA/text_encoder/model*.safetensors", **vram_config),
            ModelConfig(path=sorted(glob.glob(f"{rotated_transformer_dir}/model-*.safetensors")), **vram_config),
            ModelConfig(model_id="MiniMax/MiniMax-H3", origin_file_pattern="FL2VA/video_vae/source/model.safetensors", **vram_config),
            ModelConfig(model_id="MiniMax/MiniMax-H3", origin_file_pattern="FL2VA/audio_vae/model.safetensors", **vram_config),
        ],
        processor_config=ModelConfig(model_id="MiniMax/MiniMax-H3", origin_file_pattern="FL2VA/processor/"),
        vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 2,
    )

    # 4-step student, no CFG; video shift 12 / audio shift 3
    video, audio = pipe(
        prompt=prompt, height=height, width=width, num_frames=num_frames, seed=seed,
        num_inference_steps=4, cfg_scale=1.0, flow_shift=12.0, audio_flow_shift=3.0,
    )
    write_video_audio(video=video, audio=audio, output_path=output_path, fps=24, audio_sample_rate=32000)
    print(f"saved to {output_path}")


if __name__ == "__main__":
    main()
