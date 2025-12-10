import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "sberbank-ai/rugpt3small_based_on_gpt2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)


def generate_poem(prompt: str, max_length: int = 80, num_return_sequences: int = 1) -> list[str]:
    input_ids = tokenizer.encode(prompt, return_tensors="pt")

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_length=max_length,
            num_return_sequences=num_return_sequences,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=0.9,
            eos_token_id=tokenizer.eos_token_id,
        )

    poems = []
    for seq in output:
        text = tokenizer.decode(seq, skip_special_tokens=True)
        poems.append(text)
    return poems


if __name__ == "__main__":
    prompt = input("Введи начало стиха: ")
    poems = generate_poem(prompt)
    print("\n--- Стих ---\n")
    print(poems[0])
