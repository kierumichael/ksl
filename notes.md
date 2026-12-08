# KSL Sign Language Recognition

## Data Source
- Site: ksldictionary.com (Joomla, static HTML)
- ~8,926 signs
- Video: /videos/{id}.mp4 (direct mp4)
- Text: word + description + memory aid

## Structure
ksl/
  manifest.json   # [{id, word, video, source_url}]
  videos/         # 00000.mp4, 00001.mp4, ...
  scrape.py       # scraper script
  extract.py      # MediaPipe landmark extraction

## Pipeline
1. Scrape text + video (done)
2. Extract landmarks: MediaPipe Hands → (30, 126) .npy
3. Train model: two-stage or embedding-based
4. Infer: webcam/video → landmarks → predict word

## Blocker
- MediaPipe has no Android/Termux wheel
- Extraction must run on desktop or Colab

## Status
- [x] Scraping confirmed (static HTML)
- [x] GitHub backup
- [ ] Run scraper
- [ ] Extract landmarks
- [ ] Train model   
## Next Steps
- [ ] Run extract.py on desktop/Colab (10 samples)
- [ ] Verify .npy shape (30, 126)
- [ ] Scale scraper to all 8,926 signs
- [ ] Extract all landmarks
- [ ] Train embedding model (Colab)
- [ ] Build inference app 
I'm at the extract landmarks stage, ready to run on desktop
## Status
- [x] Scraping confirmed (static HTML)
- [x] GitHub backup
- [x] Extract landmarks (10 samples)
- [x] Pipeline validated (cosine NN)
- [x] Model architecture defined (LSTM)
- [ ] Scale scraper to 8,926 (running)
- [ ] Extract all landmarks
- [ ] Train on full dataset
- [ ] Build inference app   
