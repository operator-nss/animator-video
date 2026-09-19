"""HunyuanVideo 1.5 I2V with an optional end_image: pins the last latent frame
the same way the upstream node pins the first, so first and last frames match
and the generated video loops by construction."""

import torch
import comfy.utils
import node_helpers
from nodes import MAX_RESOLUTION


class HunyuanVideo15ImageToVideoLoop:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "width": ("INT", {"default": 848, "min": 16, "max": MAX_RESOLUTION, "step": 16}),
                "height": ("INT", {"default": 480, "min": 16, "max": MAX_RESOLUTION, "step": 16}),
                "length": ("INT", {"default": 33, "min": 1, "max": MAX_RESOLUTION, "step": 4}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
            },
            "optional": {
                "start_image": ("IMAGE",),
                "end_image": ("IMAGE",),
                "clip_vision_output": ("CLIP_VISION_OUTPUT",),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "encode"
    CATEGORY = "model/conditioning/hunyuan video"

    def encode(self, positive, negative, vae, width, height, length, batch_size,
               start_image=None, end_image=None, clip_vision_output=None):
        device = comfy.model_management.intermediate_device()
        latent = torch.zeros([batch_size, 32, ((length - 1) // 4) + 1, height // 16, width // 16], device=device)

        if start_image is not None:
            start_image = comfy.utils.common_upscale(start_image[:length].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
            encoded = vae.encode(start_image[:, :, :, :3])
            concat_latent_image = torch.zeros(latent.shape, device=device)
            concat_latent_image[:, :, :encoded.shape[2], :, :] = encoded
            mask = torch.ones((1, 1, latent.shape[2], latent.shape[3], latent.shape[4]), device=device)
            mask[:, :, :((start_image.shape[0] - 1) // 4) + 1] = 0.0

            if end_image is not None:
                end_image = comfy.utils.common_upscale(end_image[:length].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
                end_encoded = vae.encode(end_image[:, :, :, :3])
                n = end_encoded.shape[2]
                if n < latent.shape[2]:
                    concat_latent_image[:, :, -n:, :, :] = end_encoded
                    mask[:, :, -n:] = 0.0

            positive = node_helpers.conditioning_set_values(positive, {"concat_latent_image": concat_latent_image, "concat_mask": mask})
            negative = node_helpers.conditioning_set_values(negative, {"concat_latent_image": concat_latent_image, "concat_mask": mask})

        if clip_vision_output is not None:
            positive = node_helpers.conditioning_set_values(positive, {"clip_vision_output": clip_vision_output})
            negative = node_helpers.conditioning_set_values(negative, {"clip_vision_output": clip_vision_output})

        return (positive, negative, {"samples": latent})


NODE_CLASS_MAPPINGS = {"HunyuanVideo15ImageToVideoLoop": HunyuanVideo15ImageToVideoLoop}
