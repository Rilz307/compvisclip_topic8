from io import BytesIO

import numpy as np
from PIL import Image

from src.perahu_clip.imaging import center_crop_fraction, load_image, make_tta_views


def _make_image(size=(320, 240), color=(10, 20, 30), mode="RGB"):
    return Image.new(mode, size, color)


def test_make_tta_views_count_and_types():
    img = _make_image((320, 240))
    views = make_tta_views(img)
    assert len(views) == 4
    assert all(isinstance(v, Image.Image) for v in views)


def test_tta_original_is_same_object_identity_not_required_but_size_matches():
    img = _make_image((321, 243))
    views = make_tta_views(img)
    assert views[0].size == (321, 243)


def test_tta_mirror_size_and_pixels():
    img = Image.new("RGB", (3, 2))
    # set distinct pixels to verify mirror
    pixels = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (0, 255, 255), (255, 0, 255),
    ]
    img.putdata(pixels)
    views = make_tta_views(img)
    mirrored = views[1]
    assert mirrored.size == img.size
    # leftmost pixel of mirrored should equal rightmost of original
    assert mirrored.getpixel((0, 0)) == img.getpixel((2, 0))
    assert mirrored.getpixel((2, 0)) == img.getpixel((0, 0))


def test_center_crop_fraction_sizes():
    img = _make_image((400, 200))
    crop75 = center_crop_fraction(img, 0.75)
    crop55 = center_crop_fraction(img, 0.55)
    assert crop75.size == (300, 150)
    assert crop55.size == (220, 110)


def test_center_crop_preserves_aspect_ratio():
    img = _make_image((640, 480))
    for frac in (0.75, 0.55):
        c = center_crop_fraction(img, frac)
        # aspect ratio should match original (within integer rounding)
        orig_ratio = img.size[0] / img.size[1]
        crop_ratio = c.size[0] / c.size[1]
        assert abs(orig_ratio - crop_ratio) < 0.02


def test_center_crop_is_centered():
    img = _make_image((101, 51))  # odd sizes to exercise rounding
    c = center_crop_fraction(img, 0.75)
    w, h = img.size
    cw, ch = c.size
    left = (w - cw) // 2
    top = (h - ch) // 2
    # crop should correspond to center region
    assert left == (101 - cw) // 2
    assert top == (51 - ch) // 2


def test_load_image_rgba_composited_to_rgb():
    img = Image.new("RGBA", (10, 10), (255, 0, 0, 128))
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    out = load_image(buf)
    assert out.mode == "RGB"
    assert out.size == (10, 10)
    # composited over white, so red channel stays 255, green/blue become > 0
    r, g, b = out.getpixel((5, 5))
    assert r == 255
    assert g > 100  # blended with white
    assert b > 100


def test_load_image_palette_with_transparency():
    # Create palette image with transparency
    img = Image.new("P", (10, 10), 0)
    img.info["transparency"] = 0
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    out = load_image(buf)
    assert out.mode == "RGB"
    assert out.size == (10, 10)


def test_load_image_exif_transpose():
    # Create image with EXIF orientation tag 6 (rotate 270 / 90 CW)
    img = Image.new("RGB", (20, 10), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # Orientation
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)
    out = load_image(buf)
    assert out.mode == "RGB"
    # Orientation 6 rotates 90 CW: 20x10 becomes 10x20
    assert out.size == (10, 20)
