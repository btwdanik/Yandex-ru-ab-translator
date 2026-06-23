import os
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

# Загружаем токен из .env файла
load_dotenv()

MODEL_ID = "facebook/nllb-200-distilled-1.3B"
LOCAL_DIR = Path("weights/nllb-200-distilled-1.3B")

HF_TOKEN = os.environ.get("HF_TOKEN")

def main():
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(LOCAL_DIR),
        local_dir_use_symlinks=False,
        token=HF_TOKEN,
    )

    print(f"Модель загружена в: {LOCAL_DIR}")

if __name__ == "__main__":
    main()
