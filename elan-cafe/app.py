"""Streamlit entry point for the Élan Café cinematic web experience."""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import re
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
FRAMES_DIR = ASSETS_DIR / "frames"
MODELS_DIR = ASSETS_DIR / "model"
INDEX_HTML_PATH = BASE_DIR / "index.html"

IMAGE_EXTS = {".webp", ".png", ".jpg", ".jpeg"}
MODEL_EXTS = {".glb", ".gltf"}


def _natural_sort_key(path: Path) -> tuple:
    """Sort frame filenames naturally (e.g., frame-2 before frame-10)."""
    parts = re.split(r"(\d+)", path.name.lower())
    return tuple(int(p) if p.isdigit() else p for p in parts)


def _file_to_data_uri(path: Path) -> str:
    """Encode a binary asset file into a base64 data URI."""
    ext = path.suffix.lower()
    if ext == ".webp":
        mime = "image/webp"
    elif ext == ".png":
        mime = "image/png"
    elif ext in {".jpg", ".jpeg"}:
        mime = "image/jpeg"
    elif ext == ".glb":
        mime = "model/gltf-binary"
    elif ext == ".gltf":
        mime = "model/gltf+json"
    else:
        mime, _ = mimetypes.guess_type(path.name)
        mime = mime or "application/octet-stream"

    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _compute_assets_signature() -> str:
    """Compute a lightweight fingerprint of assets/ so cache refreshes when files change."""
    if not ASSETS_DIR.exists():
        return "empty"
    entries: list[str] = []
    for p in sorted(ASSETS_DIR.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            stat = p.stat()
            entries.append(f"{p.relative_to(ASSETS_DIR).as_posix()}:{stat.st_size}:{int(stat.st_mtime)}")
    if INDEX_HTML_PATH.exists():
        stat = INDEX_HTML_PATH.stat()
        entries.append(f"index.html:{stat.st_size}:{int(stat.st_mtime)}")
    return hashlib.sha256("|".join(entries).encode("utf-8")).hexdigest()


@st.cache_data(show_spinner=False)
def build_embedded_html(_signature: str) -> str:
    """Load index.html and inject auto-detected animation frames, 3D models, and menu assets."""
    html = INDEX_HTML_PATH.read_text(encoding="utf-8")

    # 1. Auto-detect animation frames in assets/frames/
    frame_uris: list[str] = []
    dedup_cache: dict[str, str] = {}
    if FRAMES_DIR.exists():
        frame_files = sorted(
            [p for p in FRAMES_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=_natural_sort_key,
        )
        for frame_path in frame_files:
            raw = frame_path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest not in dedup_cache:
                ext = frame_path.suffix.lower()
                mime = "image/webp" if ext == ".webp" else ("image/png" if ext == ".png" else "image/jpeg")
                dedup_cache[digest] = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
            frame_uris.append(dedup_cache[digest])

    # 2. Auto-detect optional GLB/GLTF 3D models in assets/model/ or assets/
    model_uris: list[str] = []
    model_candidates: list[Path] = []
    if MODELS_DIR.exists():
        model_candidates.extend(
            sorted([p for p in MODELS_DIR.iterdir() if p.is_file() and p.suffix.lower() in MODEL_EXTS])
        )
    if ASSETS_DIR.exists():
        model_candidates.extend(
            sorted([p for p in ASSETS_DIR.iterdir() if p.is_file() and p.suffix.lower() in MODEL_EXTS])
        )
    for model_path in model_candidates:
        model_uris.append(_file_to_data_uri(model_path))

    # 3. Embed menu, story, and fallback product images keyed by relative asset path
    embedded_files: dict[str, str] = {}
    if ASSETS_DIR.exists():
        for asset_path in sorted(ASSETS_DIR.rglob("*")):
            if not asset_path.is_file():
                continue
            rel = asset_path.relative_to(ASSETS_DIR).as_posix()
            if rel.startswith("frames/") or rel.startswith("model/") or rel == "manifest.json":
                continue
            if asset_path.suffix.lower() in IMAGE_EXTS:
                embedded_files[rel] = _file_to_data_uri(asset_path)

    payload = {
        "frames": frame_uris,
        "models": model_uris,
        "files": embedded_files,
        "frameCount": len(frame_uris),
    }

    injection = f"<script>window.__ELAN_ASSETS__ = {json.dumps(payload)};</script>"
    if "</head>" in html:
        return html.replace("</head>", f"{injection}\n</head>", 1)
    return injection + html


def main() -> None:
    st.set_page_config(
        page_title="Élan Café — Signature S'mores Iced Latte",
        page_icon="☕",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    # Hide all default Streamlit UI chrome and make the embedded website occupy the full viewport
    st.markdown(
        """
        <style>
          html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
            margin: 0 !important;
            padding: 0 !important;
            background: #100A07 !important;
            overflow: hidden !important;
          }
          header[data-testid="stHeader"],
          [data-testid="stToolbar"],
          [data-testid="stDecoration"],
          [data-testid="stStatusWidget"],
          [data-testid="stSidebar"],
          #MainMenu,
          footer {
            display: none !important;
            visibility: hidden !important;
          }
          [data-testid="stMainBlockContainer"],
          .block-container,
          section.main > div {
            padding: 0 !important;
            margin: 0 !important;
            max-width: 100% !important;
          }
          [data-testid="stIFrame"],
          iframe[title="st.iframe"],
          iframe {
            position: fixed !important;
            inset: 0 !important;
            width: 100vw !important;
            height: 100vh !important;
            border: none !important;
            margin: 0 !important;
            padding: 0 !important;
            z-index: 99999 !important;
            background: #100A07 !important;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )

    signature = _compute_assets_signature()
    full_html = build_embedded_html(signature)
    components.html(full_html, height=900, scrolling=True)


if __name__ == "__main__":
    main()
