"""Load 50 COCO val2017 images by direct HTTP from images.cocodataset.org.

The HuggingFaceM4/COCO path was tried initially but is broken in our environment
(requires trust_remote_code AND a script file that 404s under the hood);
importing `datasets` also monkey-patches the socket layer in a way that mangled
requests.get timeouts in the fallback path. So this module skips HF entirely.

The COCO val2017 image IDs below were head-checked against
images.cocodataset.org/val2017/* and all 50 return 200. Cached on first fetch.
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Tuple
import time
import requests
from PIL import Image


# 50 validated COCO val2017 image IDs. All return HTTP 200 from
# http://images.cocodataset.org/val2017/{id:012d}.jpg
COCO_VAL_IDS: list[int] = [
    139, 285, 632, 724, 776, 785, 802, 872, 885, 1000,
    1268, 1296, 1353, 1425, 1490, 1503, 1532, 1584, 1675, 1761,
    1818, 1993, 2006, 2149, 2153, 2261, 2299, 2431, 2473, 2532,
    2587, 2592, 2685, 2923, 3156, 3255, 3501, 3553, 3661, 3845,
    3934, 4134, 4395, 4495, 4765, 5037, 5060, 5193, 5503, 5586,
]


def _fetch_with_retries(url: str, dest: Path, max_attempts: int = 5) -> None:
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return
        except Exception as e:
            last_exc = e
            wait = min(2 ** attempt, 30)
            print(f"  [data] fetch attempt {attempt}/{max_attempts} failed for {url}: "
                  f"{e!r}; sleeping {wait}s")
            time.sleep(wait)
    assert last_exc is not None
    raise last_exc


def load_images(
    n: int = 50,
    size: Tuple[int, int] = (448, 448),
    seed: int = 7,           # unused; kept for signature compatibility
    cache_dir: str = "outputs/cache/coco",
) -> List[Tuple[str, Image.Image]]:
    """Return a list of (id, PIL.Image) of length ``n``.

    Reads from `cache_dir` first; fetches over HTTP only when an image is missing.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out: List[Tuple[str, Image.Image]] = []
    for img_id in COCO_VAL_IDS[:n]:
        local = cache / f"{img_id:012d}.jpg"
        if not local.exists():
            url = f"http://images.cocodataset.org/val2017/{img_id:012d}.jpg"
            _fetch_with_retries(url, local)
        img = Image.open(local).convert("RGB").resize(size, Image.LANCZOS)
        out.append((f"coco_{img_id}", img))
    return out
