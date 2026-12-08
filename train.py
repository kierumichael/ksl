import requests, time, os, json
from bs4 import BeautifulSoup

s = requests.Session()
base = "https://www.ksldictionary.com"
os.makedirs("videos", exist_ok=True)

# Gather all links across all pages
all_links = []
offset = 0
while True:
    r = s.get(f"{base}/dictionary?limitstart={offset}")
    soup = BeautifulSoup(r.text, "html.parser")
    links = [a["href"] for a in soup.select(
        "a[href*='/dictionary/sign/']")]
    if not links:
        break
    all_links.extend(links)
    offset += 20
    time.sleep(1)

print(f"Total: {len(all_links)} signs")

# Download
manifest = []
for i, href in enumerate(all_links):
    if os.path.exists(f"videos/{i:05d}.mp4"):
        manifest.append({"id": i, "word": f"sign_{i}",
                         "video": f"videos/{i:05d}.mp4"})
        continue

    r = s.get(f"{base}{href}")
    soup = BeautifulSoup(r.text, "html.parser")

    word = soup.select_one("h1")
    word = word.text.strip() if word else f"sign_{i}"

    src = soup.select_one("video source")
    if not src:
        continue
    video_url = f"{base}{src['src']}"

    vr = s.get(video_url, stream=True)
    with open(f"videos/{i:05d}.mp4", "wb") as f:
        for chunk in vr.iter_content(65536):
            f.write(chunk)

    manifest.append({"id": i, "word": word,
                     "video": f"videos/{i:05d}.mp4",
                     "source_url": f"{base}{href}"})
    print(f"[{i+1}/{len(all_links)}] {word}")
    time.sleep(0.5)

with open("manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)   
