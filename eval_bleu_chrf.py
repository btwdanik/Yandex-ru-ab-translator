import csv

import sacrebleu
import torch

from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftModel


MODEL_TYPE = "nllb"  # gemma / nllb смотря какую модель вы хотите оценить
VAL_PATH = "dataset_nllb/val.csv"  # dataset_gemma/val.csv / dataset_nllb/val.csv в зависимости от того, какую модель оцениваете

GEMMA_ADAPTER_DIR = "adapter/gemma-3-ru-ab-translator"
GEMMA_BASE_MODEL_DIR = "weights/gemma-3-1b-it"

NLLB_ADAPTER_DIR = "adapter/nllb-200-distilled-1.3b-ru-ab-translator"
NLLB_BASE_MODEL_DIR = "weights/nllb-200-distilled-1.3B"

SOURCE_LANG = "rus_Cyrl"
INSTRUCTION = "Переведи с русского на абхазский:"

SOURCE_COLUMNS = ("src", "source", "ru", "text", "input")
REFERENCE_COLUMNS = ("tgt", "target", "ab", "translation", "label")

MAX_EXAMPLES = 100 # Можно взять к примеру 1000 примеров, для более точной оценки
MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 192
NUM_BEAMS = 4
BATCH_SIZE = 4

def chunked(items, size):
    for start in range(0, len(items), size):
        yield start, items[start:start + size]


def get_column(row, columns):
    for column in columns:
        if column in row:
            return column


def read_val_rows():
    with open(VAL_PATH, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))[:MAX_EXAMPLES]


def clean_translation(text):
    bad_tokens = [
        "<bos>",
        "<eos>",
        "<pad>",
        "<s>",
        "</s>",
        "<start_of_turn>",
        "<end_of_turn>",
        "model",
        "rus_Cyrl",
        "abk_Cyrl",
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


def build_gemma_prompts(tokenizer, texts):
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


def load_gemma(device, dtype):
    tokenizer = AutoTokenizer.from_pretrained(
        GEMMA_BASE_MODEL_DIR,
        padding_side="left",
        local_files_only=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        GEMMA_BASE_MODEL_DIR,
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )

    model = PeftModel.from_pretrained(
        model,
        GEMMA_ADAPTER_DIR,
        local_files_only=True,
    )
    model = model.merge_and_unload()

    model.to(device)
    model.eval()
    return tokenizer, model, None


def load_nllb(device, dtype):
    tokenizer = AutoTokenizer.from_pretrained(
        NLLB_ADAPTER_DIR,
        src_lang=SOURCE_LANG,
        padding_side="right",
        local_files_only=True,
    )
    tokenizer.src_lang = SOURCE_LANG

    with open(f"{NLLB_ADAPTER_DIR}/target_lang_id.txt", "r", encoding="utf-8") as f:
        target_lang_id = int(f.read().strip())

    model = AutoModelForSeq2SeqLM.from_pretrained(
        NLLB_BASE_MODEL_DIR,
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )

    model.resize_token_embeddings(len(tokenizer))

    model = PeftModel.from_pretrained(
        model,
        NLLB_ADAPTER_DIR,
        local_files_only=True,
    )
    model = model.merge_and_unload()

    model.to(device)
    model.eval()
    return tokenizer, model, target_lang_id


def generate_gemma(tokenizer, model, texts, device):
    translations = []

    with torch.inference_mode():
        for _, batch_texts in chunked(texts, BATCH_SIZE):
            prompts = build_gemma_prompts(tokenizer, batch_texts)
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

            decoded = tokenizer.batch_decode(
                outputs[:, input_length:],
                skip_special_tokens=True,
            )
            translations.extend([clean_translation(text) for text in decoded])

    return translations


def generate_nllb(tokenizer, model, texts, target_lang_id, device):
    translations = []

    with torch.inference_mode():
        for _, batch_texts in chunked(texts, BATCH_SIZE):
            inputs = tokenizer(
                [str(text).strip() for text in batch_texts],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_INPUT_TOKENS,
            ).to(device)

            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=NUM_BEAMS,
                do_sample=False,
                top_p=None,
                top_k=None,
                early_stopping=True,
                forced_bos_token_id=target_lang_id,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            decoded = tokenizer.batch_decode(
                outputs,
                skip_special_tokens=True,
            )
            translations.extend([clean_translation(text) for text in decoded])

    return translations


def main():
    val_rows = read_val_rows()
    src_column = get_column(val_rows[0], SOURCE_COLUMNS)
    ref_column = get_column(val_rows[0], REFERENCE_COLUMNS)

    sources = [row[src_column] for row in val_rows]
    references = [row[ref_column] for row in val_rows]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    if MODEL_TYPE == "gemma":
        tokenizer, model, target_lang_id = load_gemma(device, dtype)
        hypotheses = generate_gemma(tokenizer, model, sources, device)
    else:
        tokenizer, model, target_lang_id = load_nllb(device, dtype)
        hypotheses = generate_nllb(tokenizer, model, sources, target_lang_id, device)

    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    chrf = sacrebleu.corpus_chrf(hypotheses, [references])

    print(f"Количество примеров: {len(hypotheses)}")
    print(f"BLEU: {bleu.score:.2f}")
    print(f"chrF: {chrf.score:.2f}")

if __name__ == "__main__":
    main()
