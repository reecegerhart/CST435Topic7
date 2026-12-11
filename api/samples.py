"""Turn a freshly generated image into a persisted-by-hash sample + signed manifest."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from api import provenance as prov


def make_record(
    *,
    run_id: int,
    model_kind: str,
    params: Dict[str, Any],
    gray_raw: np.ndarray,
    model_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Watermark the raw sample, hash it, thumbnail it, build + sign its manifest.

    ``sample_id`` is deterministic: sha256(watermark_id | image_sha256)[:16]. The same
    run + params therefore yields the same stable id (re-asking never duplicates a row).
    """
    signer = prov.get_signer()
    watermark_id = prov.make_watermark_id({"run_id": run_id, "kind": model_kind, "params": params})
    marked = prov.embed_watermark(gray_raw, watermark_id)
    image_sha256 = prov.sha256_hex(marked.tobytes())
    sample_id = prov.sha256_hex((watermark_id + image_sha256).encode())[:16]
    thumb = prov.make_thumbnail_b64(marked)
    claim = prov.build_claim(
        sample_id=sample_id,
        image_sha256=image_sha256,
        thumb_png_b64=thumb,
        watermark_id=watermark_id,
        model_kind=model_kind,
        params=params,
        model_info=model_info,
        key_id=signer.key_id,
    )
    bundle = signer.sign(claim)
    return {
        "gray": marked,
        "png_b64": prov.png_b64(marked),
        "sample": {
            "sample_id": sample_id,
            "run_id": run_id,
            "model_kind": model_kind,
            "params": params,
            "image_sha256": image_sha256,
            "watermark_id": watermark_id,
            "thumb_png_b64": thumb,
        },
        "manifest": {
            "sample_id": sample_id,
            "manifest": bundle,
            "signature": bundle["signature"],
            "key_id": bundle["key_id"],
        },
        "bundle": bundle,
    }
