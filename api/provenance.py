"""C2PA-style provenance: signed manifests, a soft-binding watermark, and thumbnails.

This is "C2PA-*style*", not C2PA-conformant: the claim/assertion layout and the
``c2pa.actions`` / ``c2pa.hash.data`` labels follow the C2PA data model, the claim is
signed with Ed25519, but the manifest is stored beside the image (in Supabase), not
embedded as JUMBF, and the signer is a bare key, not an X.509 chain. README section
"What the manifest proves (and does not)" spells out the consequences.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from PIL import Image

MANIFEST_CONTEXT = "genstudio-c2pa-lite/1"
GENERATOR = "GenStudio/1.0"
AI_SOURCE_TYPE = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
WATERMARK_BITS = 64
THUMB_SIZE = 14


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def canonical_json(obj: Any) -> bytes:
    """Deterministic JSON (sorted keys, no whitespace) -- the exact bytes that are signed."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def png_bytes(gray: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(gray, "L").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def png_b64(gray: np.ndarray) -> str:
    return base64.b64encode(png_bytes(gray)).decode("ascii")


# ---------------------------------------------------------------------------
# Thumbnail: the ONLY pixels ever persisted (14x14, ~200 bytes). Never raw samples.
# ---------------------------------------------------------------------------
def make_thumbnail_b64(gray: np.ndarray) -> str:
    im = Image.fromarray(gray, "L").resize((THUMB_SIZE, THUMB_SIZE), Image.BOX)
    return png_b64(np.asarray(im, dtype=np.uint8))


# ---------------------------------------------------------------------------
# Watermark: 64 bits in the LSBs of the first 64 pixels. Deliberately simple and
# FRAGILE (dies on resize / JPEG / re-quantisation); it is a soft binding that lets
# a verbatim PNG be traced back to its manifest, nothing more.
# ---------------------------------------------------------------------------
def make_watermark_id(context: Dict[str, Any]) -> str:
    return sha256_hex(canonical_json(context))[: WATERMARK_BITS // 4]  # 16 hex chars = 64 bits


def embed_watermark(gray: np.ndarray, watermark_id: str) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(watermark_id), dtype=np.uint8))
    out = gray.copy().reshape(-1)
    out[:WATERMARK_BITS] = (out[:WATERMARK_BITS] & 0xFE) | bits
    return out.reshape(gray.shape)


def extract_watermark(gray: np.ndarray) -> str:
    bits = (gray.reshape(-1)[:WATERMARK_BITS] & 1).astype(np.uint8)
    return np.packbits(bits).tobytes().hex()


# ---------------------------------------------------------------------------
# Signer
# ---------------------------------------------------------------------------
class Signer:
    """Ed25519 signer. Persistent if PROVENANCE_SIGNING_KEY (base64 32-byte seed) is set."""

    def __init__(self, seed_b64: Optional[str] = None):
        self.persistent = bool(seed_b64)
        if seed_b64:
            self._key = Ed25519PrivateKey.from_private_bytes(base64.b64decode(seed_b64))
        else:  # ephemeral: fine for dev/tests, meaningless as a trust anchor
            self._key = Ed25519PrivateKey.generate()
        self.public_raw = self._key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        self.public_b64 = base64.b64encode(self.public_raw).decode("ascii")
        self.key_id = sha256_hex(self.public_raw)[:16]

    def sign(self, claim: Dict[str, Any]) -> Dict[str, Any]:
        sig = self._key.sign(canonical_json(claim))
        return {
            "claim": claim,
            "signature": base64.b64encode(sig).decode("ascii"),
            "alg": "Ed25519",
            "key_id": self.key_id,
            "public_key": self.public_b64,
        }


_signer: Optional[Signer] = None


def get_signer() -> Signer:
    global _signer
    if _signer is None:
        _signer = Signer(os.environ.get("PROVENANCE_SIGNING_KEY") or None)
    return _signer


def reset_signer() -> None:
    global _signer
    _signer = None


def new_signing_key_b64() -> str:
    """Generate a value for PROVENANCE_SIGNING_KEY."""
    raw = Ed25519PrivateKey.generate().private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
    )
    return base64.b64encode(raw).decode("ascii")


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def build_claim(
    *,
    sample_id: str,
    image_sha256: str,
    thumb_png_b64: str,
    watermark_id: str,
    model_kind: str,
    params: Dict[str, Any],
    model_info: Dict[str, Any],
    key_id: str,
) -> Dict[str, Any]:
    agent = {"ddpm": "GenStudio DDPM", "vae": "GenStudio VAE"}.get(model_kind, "GenStudio")
    return {
        "@context": MANIFEST_CONTEXT,
        "claim_generator": GENERATOR,
        "instance_id": f"urn:genstudio:sample:{sample_id}",
        "format": "image/png",
        "assertions": [
            {
                "label": "c2pa.actions",
                "data": {
                    "actions": [
                        {
                            "action": "c2pa.created",
                            "digitalSourceType": AI_SOURCE_TYPE,
                            "softwareAgent": agent,
                            "parameters": params,
                        }
                    ]
                },
            },
            {
                "label": "c2pa.hash.data",
                "data": {
                    "alg": "sha256",
                    "hash": image_sha256,
                    "scope": "HxW uint8 grayscale pixel bytes, row-major, watermark included",
                },
            },
            {"label": "genstudio.model", "data": model_info},
            {"label": "genstudio.watermark", "data": {"scheme": "lsb-64", "watermark_id": watermark_id}},
            {
                "label": "genstudio.thumbnail",
                "data": {"sha256": sha256_hex(base64.b64decode(thumb_png_b64)), "size": THUMB_SIZE},
            },
        ],
        "signature_info": {
            "alg": "Ed25519",
            "key_id": key_id,
            "issued": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }


def assertion(claim: Dict[str, Any], label: str) -> Dict[str, Any]:
    for a in claim.get("assertions", []):
        if a.get("label") == label:
            return a["data"]
    return {}


def verify_bundle(
    bundle: Dict[str, Any], trusted_key_ids: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Check the signature over the claim. ``key_trusted`` is True only if the key id is pinned."""
    out = {"signature_valid": False, "key_id": bundle.get("key_id"), "key_trusted": False}
    try:
        pub = Ed25519PublicKey.from_public_bytes(base64.b64decode(bundle["public_key"]))
        pub.verify(base64.b64decode(bundle["signature"]), canonical_json(bundle["claim"]))
        out["signature_valid"] = True
        raw = base64.b64decode(bundle["public_key"])
        out["key_id_matches_key"] = sha256_hex(raw)[:16] == bundle.get("key_id")
    except (InvalidSignature, KeyError, ValueError, TypeError):
        pass
    out["key_trusted"] = bool(
        out["signature_valid"]
        and out.get("key_id_matches_key")
        and trusted_key_ids
        and bundle.get("key_id") in trusted_key_ids
    )
    return out
