import numpy as np
import pytest


@pytest.mark.skipif(True, reason="Butuh model+torch+internet; jalankan manual saat environment siap")
def test_clipvision_vs_full_clip_equivalence_placeholder():
    """Placeholder: tes ekuivalensi nyata ada di bawah tapi diskip otomatis jika dependensi/model tak tersedia."""
    pass


def test_clipvision_image_embeds_equivalence_if_available():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from PIL import Image

    from transformers import CLIPModel, CLIPVisionModelWithProjection, CLIPProcessor

    # Use a tiny local synthetic image; model download required.
    model_name = "openai/clip-vit-base-patch16"  # smaller for test if available
    try:
        processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
        full = CLIPModel.from_pretrained(model_name, local_files_only=True).eval()
        vis = CLIPVisionModelWithProjection.from_pretrained(model_name, local_files_only=True).eval()
    except Exception as e:
        pytest.skip(f"Model lokal tidak tersedia untuk tes ekuivalensi ({model_name}): {e}")

    img = Image.new("RGB", (224, 224), (120, 130, 140))
    px = processor(images=[img], return_tensors="pt")["pixel_values"]
    with torch.inference_mode():
        e_full = full.get_image_features(pixel_values=px).float()
        e_vis = vis(pixel_values=px).image_embeds.float()
    # Normalize before compare? spec says image_embeds same as vision_model then visual_projection path;
    # get_image_features returns projected embeds; CLIPVisionModelWithProjection also projected.
    max_abs = float((e_full - e_vis).abs().max().item())
    # Report via assertion message context
    assert max_abs <= 1e-4, f"max_abs_diff={max_abs}"
