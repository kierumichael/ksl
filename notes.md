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

## Status
- [x] Scraping confirmed (static HTML)
- [x] GitHub backup
- [ ] Run scraper
- [ ] Extract landmarks
- [ ] Train model   
