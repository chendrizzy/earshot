"""Fetch CC0 / public-domain clips from Wikimedia Commons into tests/corpus/free and add them to manifest.json.
Licence is read from the Commons API (LicenseShortName) and only CC0 / Public domain is accepted."""
import json, os, sys, tempfile, time, urllib.parse, urllib.request
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from earshot.analysis import loudness

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus")
UA = {"User-Agent": "earshot-corpus/1.0"}
CLIPS = [  # (class, Commons title, start fraction)
    ("spoken_voice", "File:LibriVox - Winnie-the-Pooh (1926) 00.mp3", .15),
    ("piano_acoustic", "File:Beethoven - Piano Sonata No. 28 in A Major, Op. 101 - I. Etwas lebhaft, und mit der innigsten Empfindung.ogg", .3),
    ("orchestral", "File:Musopen - In the Hall Of The Mountain King.ogg", .3),
    ("acoustic_guitar", "File:Audio files of spanish guitar chords 05.wav", .1),
    ("violin_solo", "File:J. S. Bach – Violin Sonata No.1 in G minor, BWV 1001, I. Adagio.ogg", .2),
]
OK = {"CC0", "Public domain"}

def api(**k):
    k["format"] = "json"
    r = urllib.request.Request("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(k), headers=UA)
    return json.load(urllib.request.urlopen(r, timeout=30))

def get(url, tries=6):
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(20 * (i + 1))

def main():
    mp = os.path.join(OUT, "manifest.json")
    man = json.load(open(mp)) if os.path.exists(mp) else {"files": {}}
    os.makedirs(os.path.join(OUT, "free"), exist_ok=True)
    for cls, title, frac in CLIPS:
        if any(v.get("page", "").endswith(title.replace(" ", "_")) for v in man["files"].values()):
            continue
        d = api(action="query", titles=title, prop="imageinfo", iiprop="extmetadata|url",
                iiextmetadatafilter="LicenseShortName|Artist")
        ii = next(iter(d["query"]["pages"].values()))["imageinfo"][0]
        lic = ii["extmetadata"]["LicenseShortName"]["value"]
        if lic not in OK:
            print("SKIP (licence)", title, lic); continue
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "src" + os.path.splitext(title)[1])
            open(src, "wb").write(get(ii["url"]))
            info = sf.info(src); n = int(25 * info.samplerate)
            start = max(0, min(int(frac * info.frames), info.frames - n))
            x, sr = sf.read(src, start=start, frames=n, dtype="float32", always_2d=True)
        name = f"free_{cls}_{sr//1000}k{x.shape[1]}c.wav"
        sf.write(os.path.join(OUT, "free", name), x, sr, subtype="FLOAT")
        L = loudness(x, sr)
        man["files"]["free/" + name] = dict(
            origin="free", cls=cls, source=ii["url"], page="https://commons.wikimedia.org/wiki/" + title.replace(" ", "_"),
            licence=lic, start_s=round(start / sr, 2), rate=sr, channels=x.shape[1], duration_s=round(len(x) / sr, 2),
            codec_source=os.path.splitext(title)[1].lstrip("."),
            peak_dbfs=round(20 * np.log10(max(float(np.abs(x).max()), 1e-12)), 2),
            lufs_integrated=L["integrated_lufs"] if np.isfinite(L["integrated_lufs"]) else None)
        print(name, sr, x.shape[1], lic)
    json.dump(man, open(mp, "w"), indent=1)

if __name__ == "__main__":
    main()
