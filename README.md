# shivanicafe — Menu Scanner

Scan a paper menu and rebuild it with a photo for every dish.

For each item the app first tries to find a real photo from the restaurant's
Google listing that depicts that dish (matched with Claude vision). If no good
match is found, it generates a photorealistic image with Gemini Imagen.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in your keys
export $(grep -v '^#' .env | xargs)
```

You need:

- `ANTHROPIC_API_KEY` — for menu OCR and photo matching (Claude Sonnet 4.6).
- `GOOGLE_API_KEY` — a Google Cloud key with the **Places API (New)** and
  **Generative Language API (Imagen)** enabled.

## Run

```bash
streamlit run app.py
```

Open the URL Streamlit prints, upload a menu photo, and wait for the dishes to
appear. Each card is labeled either "from Google" (real photo from the
restaurant's listing) or "AI-generated".

## How it works

1. `menu_extractor.py` — Claude vision reads the menu image and returns
   `{restaurant_name, items: [{name, description}]}` as JSON.
2. `places_client.py` — Google Places Text Search finds the restaurant; up to
   10 listing photos are downloaded.
3. `photo_matcher.py` — Claude vision sees all photos at once and assigns
   each menu item the best-matching photo (or none) with a confidence score.
   Matches below 0.7 confidence are dropped.
4. `image_generator.py` — Gemini Imagen generates a dish photo for items that
   didn't get a real match.
5. `app.py` — Streamlit UI; every network step is cached so re-runs are free.
