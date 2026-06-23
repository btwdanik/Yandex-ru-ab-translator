import json
import pickle
import torch

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftModel


INPUT_PATH = "input.pickle"
OUTPUT_PATH = "output.json"
ADAPTER_DIR = "adapter/nllb-200-distilled-1.3b-ru-ab-translator"
BASE_MODEL_DIR = "weights/nllb-200-distilled-1.3B" # Надо заранее скачать модель с помощью download_nllb_weights.py

SOURCE_LANG = "rus_Cyrl"
TARGET_LANG = "abk_Cyrl"

MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 192
NUM_BEAMS = 4
BATCH_SIZE = 4


def chunked(items, size):
    for start in range(0, len(items), size):
        yield start, items[start:start + size]


def write_output(rows):
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)


def clean_translation(text):
    bad_tokens = [
        "<s>",
        "</s>",
        "<pad>",
        SOURCE_LANG,
        TARGET_LANG,
        f"__{SOURCE_LANG}__",
        f"__{TARGET_LANG}__",
    ]
    for token in bad_tokens:
        text = text.replace(token, "")

    text = text.strip()
    for prefix in ("Абхазский:", "Перевод:", "Ответ:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()

    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    return text


def build_prompts(tokenizer, texts):
    prompts = []
    for text in texts:
        prompts.append(str(text).strip())
    return prompts


def main():
    with open(INPUT_PATH, "rb") as f:
        rows = pickle.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_DIR,
        src_lang=SOURCE_LANG,
        padding_side="right",
        local_files_only=True,
    )
    tokenizer.src_lang = SOURCE_LANG

    with open(f"{ADAPTER_DIR}/target_lang_id.txt", "r", encoding="utf-8") as f:
        target_lang_id = int(f.read().strip())

    model = AutoModelForSeq2SeqLM.from_pretrained(
    BASE_MODEL_DIR,
    torch_dtype=dtype,
    low_cpu_mem_usage=True,
    local_files_only=True,
)

    model.resize_token_embeddings(len(tokenizer))

    model = PeftModel.from_pretrained(
        model,
        ADAPTER_DIR,
        local_files_only=True,
    )
    
    model = model.merge_and_unload()

    model.to(device)
    model.eval()

    results = [
        {
            "rid": row["rid"],
            "translation": "",
        }
        for row in rows
    ]
    write_output(results)

    srcs = [str(row["src"]) for row in rows]

    with torch.inference_mode():
        for start, batch_texts in chunked(srcs, BATCH_SIZE):
            prompts = build_prompts(tokenizer, batch_texts)
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_INPUT_TOKENS,
            ).to(device)

            outputs = model.generate(
                **inputs,
                forced_bos_token_id=target_lang_id,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=NUM_BEAMS,
                do_sample=False,
                top_p=None,
                top_k=None,
                early_stopping=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            translations = tokenizer.batch_decode(
                outputs,
                skip_special_tokens=True,
            )

            for offset, translation in enumerate(translations):
                results[start + offset] = {
                    "rid": rows[start + offset]["rid"],
                    "translation": clean_translation(translation),
                }

            write_output(results)

    write_output(results)


if __name__ == "__main__":
    main()
