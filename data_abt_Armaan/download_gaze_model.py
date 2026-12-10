from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
URL = "https://github.com/yakhyo/gaze-estimation/releases/download/weights/resnet50_gaze.onnx"
DEST = ROOT / "models" / "resnet50_gaze.onnx"
TEMP = DEST.with_suffix(".onnx.part")

def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 10 * 1024 * 1024:
        print(f"Model already exists: {DEST}")
        return
    request = Request(URL, headers={"User-Agent": "EngineeringProject-T4"})
    try:
        with urlopen(request, timeout=60) as response, TEMP.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if TEMP.stat().st_size <= 10 * 1024 * 1024:
            raise RuntimeError("Downloaded model is unexpectedly small.")
        TEMP.replace(DEST)
        print(f"Model saved: {DEST}")
    except Exception:
        TEMP.unlink(missing_ok=True)
        raise

if __name__ == "__main__":
    main()
