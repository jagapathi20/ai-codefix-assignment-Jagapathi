from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

local_model_path = "./qwen1.5b"

print(f"Loading model from {local_model_path}...")

model = AutoModelForCausalLM.from_pretrained(
    local_model_path,
    torch_dtype="auto",
    device_map="auto"  # Uses GPU if available, otherwise CPU
)

# 2. Load Tokenizer from local files
tokenizer = AutoTokenizer.from_pretrained(local_model_path)

# 3. Define the Chat Input
prompt = "Write a Python script to create a basic snake game."
messages = [
    {"role": "system", "content": "You are Qwen, a coding assistant."},
    {"role": "user", "content": prompt}
]

# 4. Format & Tokenize
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

# 5. Generate Output
print("Generating Code...")
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=1024,  # Increased to 1024 for longer code snippets
    temperature=0.2,       # Lower temp (0.2) is better for code precision
    top_p=0.9
)

# 6. Decode Response
# Trim the input tokens so we only see the new response
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

print("-" * 50)
print(response)
print("-" * 50)