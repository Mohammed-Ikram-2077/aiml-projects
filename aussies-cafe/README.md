# Élan Café

A cinematic, responsive iced-latte campaign in one self-contained `index.html`. The product images are embedded in the page; GSAP and Google's `<model-viewer>` load from their official CDNs. A generated procedural latte model is used when WebGL is available, with the embedded product image as a fallback.

## View locally

Open `index.html` directly in a modern browser. Internet access is needed for the Google Fonts, GSAP and `<model-viewer>` scripts. No install or build step is required for the standalone page.

To use the Vite preview instead, run `npm install` once and then `npm run dev`.

## Run with Streamlit

The single HTML file is also copied to `dist/index.html` by `npm run build`. Then run:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

For Streamlit Community Cloud, use repository `Mohammed-Ikram-2077/aiml-projects`, branch `aussies-cafe`, and main file `aussies-cafe/streamlit_app.py`.

## Before launch

Replace the marked address, opening hours, contact, roaster/origin, and review placeholders with verified café information. Menu prices are sample INR prices and should be checked against the current menu.
