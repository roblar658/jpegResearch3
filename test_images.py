import os
from collections import OrderedDict
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif",
}

_IMAGE_CACHE: OrderedDict[tuple[str, float, int], np.ndarray] = OrderedDict()
_MAX_CACHE_ENTRIES = 24


def generate_synthetic_test_image(size: int = 256) -> np.ndarray:
    """
    Lager et strukturert RGB-testbilde (256x256) som utfordrer både kvadtre og intra-prediksjon.
    """
    h = w = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.zeros((h, w, 3), dtype=np.float64)

    q = size // 2
    img[:q, :q, 0] = 40 + 170 * (x[:q, :q] / q)
    img[:q, :q, 1] = 65 + 150 * (y[:q, :q] / q)
    img[:q, :q, 2] = 210 - 110 * ((x[:q, :q] + y[:q, :q]) / (2 * q))

    s_v = 128 + 75 * np.sin(2 * np.pi * x[:q, q:] / 32.0)
    img[:q, q:, 0] = s_v * 0.9
    img[:q, q:, 1] = s_v * 0.75 + 35
    img[:q, q:, 2] = 225 - s_v * 0.45

    img[q:, :q] = [246, 248, 250]
    img[q + q // 2 - 1 : q + q // 2 + 1, :q] = [45, 55, 70]
    img[q:, q // 2 - 1 : q // 2 + 1] = [45, 55, 70]
    cx = np.arange(q)
    cy = np.rint(q + q // 2 - 38 * np.sin(2 * np.pi * cx / 48.0)).astype(np.int32)
    for dx in (-1, 0, 1):
        ys = np.clip(cy + dx, q, h - 1)
        img[ys, cx] = [28, 95, 195]

    sub_x = x[q:, q:] - q
    sub_y = y[q:, q:] - q
    fine = 128 + 85 * np.sin(2 * np.pi * (sub_x + sub_y) / 14.0)
    img[q:, q:, 0] = fine
    img[q:, q:, 1] = 220 - fine * 0.55
    img[q:, q:, 2] = fine * 0.75 + 30

    dist = np.sqrt((x - q) ** 2 + (y - q) ** 2)
    ring = (dist < 30) & (dist > 21)
    inner = dist <= 21
    img[ring] = [245, 215, 65]
    img[inner, 0] = 40 + 135 * (1.0 - dist[inner] / 21.0)
    img[inner, 1] = 55 + 85 * (1.0 - dist[inner] / 21.0)
    img[inner, 2] = 165 + 65 * (1.0 - dist[inner] / 21.0)

    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _normalize_to_rgb(img: Image.Image) -> Image.Image:
    """Konverterer alle bildeformater (EXIF, 16-bit, gråtone, alfa, animert GIF) trygt til RGB."""
    if getattr(img, "is_animated", False):
        img.seek(0)

    img = ImageOps.exif_transpose(img)

    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.array(img, dtype=np.float64)
        a_min, a_max = float(arr.min()), float(arr.max())
        if a_max > 255.0:
            arr = (arr - a_min) * (255.0 / max(1e-9, a_max - a_min))
        arr_u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        return Image.fromarray(arr_u8, mode="L").convert("RGB")

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")

    return img.convert("RGB")


def clean_file_path(raw_path: str) -> str:
    """Rens limt filsti (fjerner anførselstegn og mellomrom) og utvid ~."""
    cleaned = raw_path.strip().strip('"').strip("'")
    return os.path.expanduser(cleaned)


def list_sibling_images(path: str) -> list[str]:
    """Returnerer sortert liste av alle bildefiler i samme mappe for raskt neste/forrige-bytte."""
    folder = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(folder):
        return []
    found = []
    try:
        for name in os.listdir(folder):
            ext = os.path.splitext(name)[1].lower()
            if ext in IMAGE_EXTENSIONS:
                full = os.path.join(folder, name)
                if os.path.isfile(full):
                    found.append(full)
    except OSError:
        return []
    found.sort(key=lambda p: os.path.basename(p).lower())
    return found


def load_image(path: str | None, max_size: int = 384) -> np.ndarray:
    """Last eget bilde med LRU-cache og hurtig JPEG draft-dekoding, eller generer syntetisk testbilde."""
    if path is None or not str(path).strip():
        key = ("__synthetic__", 0.0, int(max_size))
        cached = _IMAGE_CACHE.get(key)
        if cached is not None:
            _IMAGE_CACHE.move_to_end(key)
            return cached
        arr = generate_synthetic_test_image(256)
        _IMAGE_CACHE[key] = arr
        return arr

    resolved = os.path.abspath(clean_file_path(path))
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"Fant ikke bildefilen: {resolved}")

    mtime = os.path.getmtime(resolved)
    key = (resolved, mtime, int(max_size))
    cached = _IMAGE_CACHE.get(key)
    if cached is not None:
        _IMAGE_CACHE.move_to_end(key)
        return cached

    resampler = getattr(Image, "Resampling", Image).LANCZOS
    with Image.open(resolved) as src:
        # Hurtig JPEG DCT-nedskalering i libjpeg for store mobil-/kamerabilder
        if max_size and src.format == "JPEG" and max(src.size) > max_size * 2:
            try:
                src.draft("RGB", (max_size * 2, max_size * 2))
            except Exception:
                pass
        img = _normalize_to_rgb(src)
        if max_size and max(img.size) > max_size:
            img.thumbnail((max_size, max_size), resampler)
        arr = np.array(img, dtype=np.uint8)

    _IMAGE_CACHE[key] = arr
    if len(_IMAGE_CACHE) > _MAX_CACHE_ENTRIES:
        _IMAGE_CACHE.popitem(last=False)
    return arr
