import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = sys.argv[1] if len(sys.argv) > 1 else "tiny"
prompt = sys.argv[2] if len(sys.argv) > 2 else "Hello world"
device = "mps" if torch.backends.mps.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path).to(device).eval()
ids = tok(prompt, return_tensors="pt").input_ids.to(device)
out = model.generate(ids, attention_mask=torch.ones_like(ids),
                     max_new_tokens=40, do_sample=True)
print(f"device: {device}  parameters: {model.num_parameters():,}")
print("output:", repr(tok.decode(out[0], skip_special_tokens=True)))
