import json
import os
import torch
from datetime import datetime
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from huggingface_hub import login
import fire
from datasets import load_dataset
# =========================
# Quantization Config
# =========================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

PROSE_REFORMULATION_PROMPT = """Transform the provided math problem and its numerical answer into purely textual reasoning. Remove all numbers, mathematical symbols, and explicit equations, while keeping the underlying logic intact to arrive at the same conclusion.

Example:
Question: "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"
Mathematical Answer: "Natalia sold 48/2 = <<48/2=24>>24 clips in May. Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May. #### 72"
Prose Answer: To find out how many clips Natalia sold in total across both months, we first need to determine her sales for the second month based on her initial sales. Since she sold half as many clips in May as she did in April, we divide her April total into two equal parts to find her May sales. Finally, to find the combined total, we take her initial amount from April and add the newly calculated amount from May together, giving us the complete sum of clips sold over the two-month period.

Question: {question}
Mathematical Answer: {answer}
Prose Answer:"""


def generate_batch_prose(model, tokenizer, batch_items):
    """Processes an entire batch on the GPU in a single pass."""
    formatted_prompts = []
    
    # GSM8K datasets usually use "question" and "answer", but handle "instruction"/"output" (Alpaca format) fallback
    for item in batch_items:
        q = item.get("question") or item.get("instruction") or item.get("input", "")
        a = item.get("answer") or item.get("output", "")
        
        prompt = PROSE_REFORMULATION_PROMPT.format(question=q, answer=a)
        formatted_prompts.append([{"role": "user", "content": prompt}])

    # Build batched prompts with chat template
    prompts_text = [
        tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        for msg in formatted_prompts
    ]

    inputs = tokenizer(
        prompts_text,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            temperature=0.7,
            do_sample=True,
            max_new_tokens=256,
            pad_token_id=tokenizer.pad_token_id
        )

    # Decode outputs in batch
    results = []
    input_lens = [len(ids) for ids in inputs["input_ids"]]
    
    for i, out in enumerate(outputs):
        generated_text = tokenizer.decode(out[input_lens[i]:], skip_special_tokens=True).strip()
        
        item = batch_items[i]
        results.append({
            "question": item.get("question") or item.get("instruction", ""),
            "mathematical_answer": item.get("answer") or item.get("output", ""),
            "prose_answer": generated_text
        })
        
    return results


def save_batch_individually(results, output_dir, start_idx):
    """Save each sample as a separate indexed JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    for i, result in enumerate(results):
        sample_idx = start_idx + i
        output_file = os.path.join(output_dir, f"sample_{sample_idx:06d}.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


def save_checkpoint(checkpoint_path, batch_idx):
    """Save checkpoint tracker."""
    with open(checkpoint_path, "w") as f:
        json.dump({
            "last_completed_batch": batch_idx,
            "timestamp": datetime.now().isoformat()
        }, f, indent=2)


def merge_individual_files(output_dir, final_output_json):
    """Merge all individual JSON files into a single output dataset."""
    print(f"\n🔗 Merging individual files into {final_output_json}...")
    sample_files = sorted([f for f in os.listdir(output_dir) if f.startswith("sample_") and f.endswith(".json")])
    
    all_results = []
    for sample_file in tqdm(sample_files, desc="Merging files"):
        with open(os.path.join(output_dir, sample_file), 'r', encoding='utf-8') as f:
            all_results.append(json.load(f))
    
    with open(final_output_json, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Merged {len(all_results)} samples into {final_output_json}")


# =========================
# Main Execution
# =========================
def main(
    outputJson: str = "data/gsm8k_prose_answers.json",
    modelString: str = "meta-llama/Llama-3.1-8B-Instruct",
    batchSize: int = 4,
    hfToken: str = ""  # Pass HF Token or set via environment variable
):

    
    if hfToken:
        login(token=hfToken)

    output_dir = outputJson.replace('.json', '_samples')
    checkpoint_path = os.path.join(output_dir, "checkpoint.json")

    print("📥 Loading GSM8K dataset from Hugging Face...")
    raw_dataset = load_dataset("openai/gsm8k", "main", split="train")

    # Select the first 2,000 samples and convert to a list of dicts
    data = list(raw_dataset.select(range(min(2000, len(raw_dataset)))))

    print(f"📂 Loaded {len(data)} samples from GSM8K")
    print(f"📁 Intermediate samples: {output_dir}/")
    print(f"📄 Final output: {outputJson}\n")

    print(f"🤖 Loading model: {modelString}")

    tokenizer = AutoTokenizer.from_pretrained(modelString, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        modelString,
        device_map="auto",
        quantization_config=bnb_config
    ).eval()
    print("✅ Model loaded successfully\n")

    # Checkpoint handling
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r") as f:
            ckpt = json.load(f)
        start_batch = ckpt["last_completed_batch"] + 1
        print(f"🔁 Resuming from checkpoint: batch {start_batch + 1}")
    else:
        start_batch = 0

    num_batches = (len(data) + batchSize - 1) // batchSize

    print(f"🚀 Processing dataset from batch {start_batch + 1}/{num_batches}...\n")
    
    for batch_idx in tqdm(range(start_batch, num_batches), desc="Batch progress", initial=start_batch, total=num_batches):
        start = batch_idx * batchSize
        end = min(start + batchSize, len(data))
        batch = data[start:end]

        # Generate reformulations in actual batch on GPU
        batch_results = generate_batch_prose(model, tokenizer, batch)

        # Save results & update checkpoint
        save_batch_individually(batch_results, output_dir, start)
        save_checkpoint(checkpoint_path, batch_idx)

    # Merge individual files into final JSON file
    merge_individual_files(output_dir, outputJson)

    # Cleanup checkpoint file upon successful completion
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    print("\n" + "="*50)
    print(f"🎉 Reformulation complete! Final dataset written to {outputJson}")
    print("="*50)


if __name__ == "__main__":
    fire.Fire(main)