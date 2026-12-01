# Élan Café — Cinematic Specialty Café & Scroll-Linked Experience

An Apple-inspired, cinematic scrollytelling café experience built for **Élan Café**, spotlighting the signature **S'mores Iced Latte** alongside handcrafted coffees, gourmet burgers, sides, and artisan desserts.

## Project Structure

```text
elan-cafe/
├── app.py                 # Streamlit entry point (auto-detects frames, 3D models & menu assets)
├── index.html             # Custom HTML5 / CSS3 / JS frontend + HTML5 Canvas sequence engine
├── requirements.txt       # Python dependencies for Streamlit Community Cloud
├── README.md
└── assets/
    ├── latte.webp         # Assembled Signature S'mores Iced Latte (fallback & hero card)
    ├── exploded.webp      # Exploded Signature S'mores Iced Latte (two-image fallback)
    ├── manifest.json      # Optional standalone asset manifest
    ├── frames/            # Scroll-linked animation frames (auto-detected, PNG/WebP/JPG)
    ├── model/             # Optional GLB/GLTF 3D model directory (auto-detected)
    ├── coffee/            # Coffee menu photography (WebP)
    ├── burgers/           # Gourmet burger photography (WebP)
    ├── sides/             # Sides & desserts photography (WebP)
    └── story/             # Editorial café story photography (WebP)
```

## Replacing or Updating Animation & 3D Assets

- **Image Sequence (`assets/frames/`)**: Drop any ordered sequence of `.webp`, `.png`, or `.jpg` frames into `assets/frames/` (e.g., `frame-001.webp`, `frame-002.webp`, ...). Both `app.py` and the frontend automatically detect the exact frame count and adapt scroll mapping dynamically.
- **3D Model (`assets/model/`)**: Drop a `.glb` or `.gltf` file into `assets/model/`. `app.py` automatically detects it and enables the interactive 3D inspection view.
- **Two-Image Fallback**: If `assets/frames/` is empty, the engine automatically falls back to a smooth scroll-linked animation using `assets/latte.webp` and `assets/exploded.webp`.

## Running Locally

```bash
cd elan-cafe
pip install -r requirements.txt
streamlit run app.py
```

## Deploying on Streamlit Community Cloud

- **Repository**: `Mohammed-Ikram-2077/aiml-projects`
- **Branch**: `main`
- **Main file path**: `elan-cafe/app.py`

> **Note**: Ordering, shopping bag checkout, café address, and opening hours in this site are editable demonstration placeholders unless connected to a live backend.
