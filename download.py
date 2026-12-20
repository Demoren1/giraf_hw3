import hashlib
from pathlib import Path
from urllib.request import urlopen


REVISION = "1347d27bbeef34551cee8e9ac4983541487af2f4"
URL = (
    "https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/"
    f"{REVISION}/homeworks/hw03_lora_tools/data"
)
FILES = {
    "dev.jsonl": "980643f0142e9f89d18aa8fdf2781d641c9bfb51",
    "test_inputs.jsonl": "cc13f6c2ff39db186031eeb3fa09890a4bda1dd9",
    "train.jsonl": "c681d3fc84e49e92eae571b1f7da24199dbc9761",
}


def blob_id(data):
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


def main():
    directory = Path("data")
    directory.mkdir(exist_ok=True)
    for name, digest in FILES.items():
        path = directory / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(f"{URL}/{name}", timeout=120) as response:
                data = response.read()
        if blob_id(data) != digest:
            raise ValueError(f"Файл {path} отличается от версии курса")
        if not path.exists():
            path.write_bytes(data)
        print(path, len(data.splitlines()))


if __name__ == "__main__":
    main()
