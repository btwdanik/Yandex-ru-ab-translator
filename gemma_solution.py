import json
import pickle
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


INPUT_PATH = "input.pickle"
OUTPUT_PATH = "output.json"
ADAPTER_DIR = "adapter/gemma3-ru-ab-translator"
BASE_MODEL_DIR = "weights/gemma-3-1b-it" # Надо заранее скачать модель с помощью download_gemma_weights.py

INSTRUCTION = "Переведи с русского на абхазский:" 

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
        "<bos>",
        "<eos>",
        "<pad>",
        "<start_of_turn>",
        "<end_of_turn>",
        "model",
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
        messages = [
            {
                "role": "user",
                "content": f"{INSTRUCTION}\n{str(text).strip()}",
            },
        ]
        prompts.append(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return prompts


def main():
    with open(INPUT_PATH, "rb") as f:
        rows = pickle.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_DIR,
        padding_side="left",
        local_files_only=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_DIR,
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )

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
            input_length = inputs["input_ids"].shape[-1]

            outputs = model.generate(
                **inputs,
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
                outputs[:, input_length:],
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
