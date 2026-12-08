# KSL Sign Language Recognition

## Data Source
- Site: ksldictionary.com (Joomla, static HTML)
- ~8,926 signs
- Video: /videos/{id}.mp4 (direct mp4)
- Text: word + description + memory aid
- Pagination: ?limitstart=N (20 per page)

## Structure
ksl/
  scrape.py       # full scraper (paginated, retry, resume)
  extract.py      # MediaPipe landmark extraction (PC)
  model.py        # LSTM training (Termux, torch)
  infer.py        # prediction from .npy files
  manifest.json   # [{id, word, video, source_url}]
  labels.json     # {word: index}
  model.pth       # trained weights
  videos/         # 00000.mp4 ...
  landmarks/      # 00000.npy ...

## Pipeline
1. Scrape text + video
2. Extract landmarks: MediaPipe → (30, 126) .npy
3. Train LSTM (126→256→N) #Model.py
4. Infer: .npy → model → word 
5. Real-time: webcam → ONNX → model → word

## Status
- [x] Scraping confirmed (static HTML)
- [x] GitHub backup
- [x] Extract landmarks (10 samples)
- [x] Model validated on 10 samples (80%)
- [x] infer.py working (loads .npy, predicts word)
- [ ] Scale scraper to 8,926 (running on PC)
- [ ] Extract all landmarks
- [ ] Train full model
- [ ] Build real-time app (ONNX on phone)

## Blocker
- MediaPipe has no Android/Termux wheel
- Extraction must run on PC   
