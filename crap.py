import requests, time, os, json
from bs4 import BeautifulSoup

s = requests.Session()
base = "https://www.ksldictionary.com"
os.makedirs("videos", exist_ok=True)

# --- Gather all links (with cache + retry) ---
if os.path.exists("all_links.json"):
    all_links = json.load(open("all_links.json"))
    print(f"Loaded {len(all_links)} links from cache")
else:
    all_links = []
    offset = 0
    while True:
        r = None
        for attempt in range(3):
            try:
                r = s.get(
                    f"{base}/dictionary?limitstart={offset}",
                    timeout=15)
                break
            except Exception as e:
                print(f"  retry {attempt+1} at offset={offset}: {e}")
                time.sleep(5)
        if r is None:
            print(f"Failed at offset={offset}, "
                  f"saving {len(all_links)} links so far")
            with open("all_links.json", "w") as f:
                json.dump(all_links, f)
            break
        soup = BeautifulSoup(r.text, "html.parser")
        links = [a["href"] for a in soup.select(
            "a[href*='/dictionary/sign/']")]
        if not links:
            break
        all_links.extend(links)
        offset += 20
        time.sleep(0.5)
    with open("all_links.json", "w") as f:
        json.dump(all_links, f)

print(f"Total: {len(all_links)} signs")

# --- Download ---
manifest = []
failed = []

for i, href in enumerate(all_links):
    if os.path.exists(f"videos/{i:05d}.mp4"):
        manifest.append({"id": i, "word": f"sign_{i}",
                         "video": f"videos/{i:05d}.mp4"})
        continue

    for attempt in range(3):
        try:
            r = s.get(f"{base}{href}", timeout=15)
            soup = BeautifulSoup(r.text, "html.parser")
            word = soup.select_one("h1")
            word = word.text.strip() if word else f"sign_{i}"

            src = soup.select_one("video source")
            if not src:
                print(f"[{i+1}] {word} — no video")
                break

            video_url = f"{base}{src['src']}"
            vr = s.get(video_url, stream=True, timeout=30)
            with open(f"videos/{i:05d}.mp4", "wb") as f:
                for chunk in vr.iter_content(65536):
                    f.write(chunk)

            manifest.append({"id": i, "word": word,
                             "video": f"videos/{i:05d}.mp4",
                             "source_url": f"{base}{href}"})
            print(f"[{i+1}/{len(all_links)}] {word}")
            break

        except Exception as e:
            print(f"[{i+1}] attempt {attempt+1}: {e}")
            time.sleep(5)
    else:
        failed.append(i)
        print(f"[{i+1}] GAVE UP")

    # Save manifest every 100 signs (crash-proof)
    if (i + 1) % 100 == 0:
        with open("manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"  (checkpoint: {len(manifest)} saved)")

    time.sleep(0.5)

with open("manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)
print(f"\nDone. {len(manifest)} ok, {len(failed)} failed")
if failed:
    print(f"Failed IDs: {failed}")   

