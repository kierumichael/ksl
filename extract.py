import mediapipe as mp
import numpy as np
import cv2, os, glob

mp_hands = mp.solutions.hands

def extract(video_path, n_frames=30):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total - 1, n_frames, dtype=int)
    seq = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            seq.append(np.zeros(126)); continue
        results = mp_hands.process(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        lm = np.zeros(126)
        if results.multi_hand_landmarks:
            for i, hand in enumerate(
                results.multi_hand_landmarks[:2]):
                for j, p in enumerate(hand.landmark):
                    lm[i*63 + j*3 : i*63 + j*3 + 3] = [p.x, p.y, p.z]
        seq.append(lm)
    cap.release()
    return np.array(seq)

os.makedirs("landmarks", exist_ok=True)
videos = sorted(glob.glob("videos/*.mp4"))
for v in videos:
    name = os.path.splitext(os.path.basename(v))[0]
    data = extract(v)
    np.save(f"landmarks/{name}.npy", data)
    print(f"{name}: {data.shape}")   
