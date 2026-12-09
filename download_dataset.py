"""Download the original SMS Spam Collection from the UCI repository."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_FILE = DATA_DIR / "SMSSpamCollection"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_FILE.exists():
        print(f"Dataset already exists: {DATA_FILE}")
        return

    print("Downloading the official UCI SMS Spam Collection...")
    try:
        with urlopen(DATA_URL, timeout=30) as response:
            archive_bytes = response.read()
        with ZipFile(BytesIO(archive_bytes)) as archive:
            member = next(
                (name for name in archive.namelist()
                 if name.replace("\\", "/").endswith("SMSSpamCollection")),
                None
            )
            if member is None:
                raise FileNotFoundError("SMSSpamCollection was not found in the downloaded archive.")
            DATA_FILE.write_bytes(archive.read(member))
        print(f"Dataset saved to: {DATA_FILE}")
    except Exception as exc:
        raise SystemExit(
            "Dataset download failed. Check your internet connection and try again. "
            f"Official source: https://archive.ics.uci.edu/dataset/228/sms\nDetails: {exc}"
        )

if __name__ == "__main__":
    main()
