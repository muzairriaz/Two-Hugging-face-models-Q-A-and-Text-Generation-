from transformers import pipeline
import os
from pathlib import Path
# from transformers.utils import logging
# logging.set_verbosity_error()
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from transformers import AutoTokenizer, AutoModelForCausalLM

# tokenizer = AutoTokenizer.from_pretrained("deepset/bert-base-uncased-squad2")
# model = AutoModelForQuestionAnswering.from_pretrained("deepset/bert-base-uncased-squad2")
# chatbot = pipeline(task="question-answering", model=model, tokenizer=tokenizer)
#
# # Example usage of the chatbot
# question = "Which country has capital of Paris?"
# context = "France is a country in Western Europe. Its capital and largest city is Paris. The Eiffel Tower is a famous landmark in Paris."
#
# result = chatbot(question=question, context=context)
# print(f"Question: {question}")
# print(f"Answer: {result['answer']}")
# print(f"Score: {result['score']:.2f}")


# print(torch.cuda.is_available())


# Load model directly

from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen3-0.6B"

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

# prepare the model input
prompt = "Give me a short introduction to large language model."
messages = [
    {"role": "user", "content": prompt}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

# conduct text completion
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=32768
)
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

# parsing thinking content
try:
    # rindex finding 151668 (</think>)
    index = len(output_ids) - output_ids[::-1].index(151668)
except ValueError:
    index = 0

thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

print("thinking content:", thinking_content)
print("content:", content)
