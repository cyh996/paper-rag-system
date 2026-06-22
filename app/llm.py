from config import Queryconfig
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = Queryconfig.llm_model
tokenizer = AutoTokenizer.from_pretrained(model_name)
llm = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

def generate(messages, max_new_tokens=None):
    if max_new_tokens is None:
        max_new_tokens=Queryconfig.max_new_tokens
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt").to(llm.device)

    outputs = llm.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=Queryconfig.temperature,
        do_sample=Queryconfig.do_sample
    )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    )

    return response.strip()