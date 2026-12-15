from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Union

from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()  # dukung .heic
except Exception:
    # pillow-heif opsional saat import; load .heic akan gagal dengan error jelas.
    register_heif_opener = None  # type: ignore[assignment]

ImageSource = Union[str, Path, BinaryIO, BytesIO]


def load_image(path_or_file: ImageSource) -> Image.Image:
    """Muat gambar dan normalisasi ke RGB sesuai notebook.

    - Terapkan EXIF transpose.
    - Komposit alpha ke latar putih, lalu konversi RGB.
    - Jangan mengecilkan gambar; CLIPProcessor yang melakukan resize/crop.
    """
    with Image.open(path_or_file) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            return Image.alpha_composite(bg, im).convert("RGB")
        return im.convert("RGB")


def center_crop_fraction(img: Image.Image, frac: float) -> Image.Image:
    if not (0 < frac <= 1):
        raise ValueError(f"frac harus di (0, 1], mendapat {frac}")
    w, h = img.size
    cw, ch = max(1, int(round(w * frac))), max(1, int(round(h * frac)))
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


def make_tta_views(img: Image.Image) -> list[Image.Image]:
    """4 view persis notebook: original, hflip, crop 75%, crop 55%."""
    return [
        img,
        ImageOps.mirror(img),
        center_crop_fraction(img, 0.75),
        center_crop_fraction(img, 0.55),
    ]


def make_thumbnail(img: Image.Image, max_size: int = 512) -> Image.Image:
    """Thumbnail hanya untuk tampilan UI (bukan untuk inferensi)."""
    thumb = img.copy()
    thumb.thumbnail((max_size, max_size))
    return thumb
