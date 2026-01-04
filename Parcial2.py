import transformers
import textwrap
import os
import sys
import fire
import torch
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import json
import pandas as pd

from transformers import LlamaTokenizer, LlamaForCausalLM
from datasets import load_dataset
from pylab import rcParams
from typing import List
from transformers import AutoTokenizer
from datetime import datetime



#https://huggingface.co/docs/peft/index
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    prepare_model_for_kbit_training,
)

#matplotlib inline
sns.set(rc={'figure.figsize':(8, 6)})
sns.set(rc={'figure.dpi':100})
sns.set(style='white', palette='muted', font_scale=1.2)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


df = pd.read_csv("C:/Users/rafit/OneDrive/Escritorio/CODIGOS-VSC/OctavoSemestre/SistemasInteligentes/Corte2/pricerunner_aggregate_with_prices.csv", sep=",")
#columnas_excluir = ['Product ID', 'Merchant ID', 'Cluster ID', 'Category ID']  # Reemplazar con el nombre de la columna
df = df.drop(columns=['ProductID','MerchantID','ClusterID','CategoryID'])
print(df.head(10))

dataset_data = [
    {
        "instruction": "Ingresa las caracterisitcas del producto que quieres buscar.",
        "input": [row_dict["ProductTitle"], row_dict["CategoryLabel"]],
        "output": [str(row_dict["ClusterLabel"]), str(row_dict["Price"])]
    }
    for row_dict in df.to_dict(orient="records")
]
dataset_data[0]

with open("respuestas.json", "w") as f:
   json.dump(dataset_data, f)

#BASE_MODEL = "decapoda-research/llama-7b-hf"
BASE_MODEL = "4i-ai/Llama-2-7b-alpaca-es"

model = LlamaForCausalLM.from_pretrained(
    BASE_MODEL,
    load_in_4bit=True, 
    torch_dtype=torch.float16,
    device_map={"": 0}  # Asigna el modelo a la GPU 0
)




tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.pad_token_id = (
    0  # unk. we want this to be different from the eos token
)
tokenizer.padding_side = "right" # Fix weird overflow issue with fp16 training


data = load_dataset("json", data_files="respuestas.json")

data["train"]

CUTOFF_LEN = 16

def generate_prompt(data_point):
    return f"""Ingresa las caracterisitcas del producto que quieres buscar. # noqa: E501
### Instruction:
{data_point["instruction"]}
### Input:
{data_point["input"]}
### Response:
{data_point["output"]}"""

def tokenize(prompt, add_eos_token=True):
    # there's probably a way to do this with the tokenizer settings
    # but again, gotta move fast
    result = tokenizer(
        prompt,
        truncation=True,
        max_length=CUTOFF_LEN,
        padding=False,
        return_tensors=None,
    )
    if (
        result["input_ids"][-1] != tokenizer.eos_token_id
        and len(result["input_ids"]) < CUTOFF_LEN
        and add_eos_token
    ):
        result["input_ids"].append(tokenizer.eos_token_id)
        result["attention_mask"].append(1)

    result["labels"] = result["input_ids"].copy()

    return result

def generate_and_tokenize_prompt(data_point):
    full_prompt = generate_prompt(data_point)
    tokenized_full_prompt = tokenize(full_prompt)
    return tokenized_full_prompt

train_val = data["train"].train_test_split(
    test_size=5, #Original: 20. ALERT: for big daset, test_size should be bigger.
    shuffle=True,
    seed=42
)
train_data = (
    train_val["train"].shuffle().map(generate_and_tokenize_prompt)
)
val_data = (
    train_val["test"].shuffle().map(generate_and_tokenize_prompt)
)

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT= 0.05
LORA_TARGET_MODULES = ["q_proj", "v_proj",]
BATCH_SIZE = 128
MICRO_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = BATCH_SIZE // MICRO_BATCH_SIZE
LEARNING_RATE = 0.1

#####################################################################
TRAIN_STEPS = 10 #200. SON X=200, PERO DEJE SOLAMENTE X=5 PARA PROBAR.
#####################################################################

OUTPUT_DIR = "experiments"

model = prepare_model_for_kbit_training(model)

config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=LORA_TARGET_MODULES,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, config)
model.print_trainable_parameters()

training_arguments = transformers.TrainingArguments(
    per_device_train_batch_size=MICRO_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    warmup_steps=100,
    max_steps=TRAIN_STEPS,
    learning_rate=LEARNING_RATE,
    fp16=True,
    logging_steps=10,
    optim="adamw_torch",
    evaluation_strategy="steps",
    save_strategy="steps",
    eval_steps=20, #50  originalmente
    save_steps=40, #50 originalmente.
    output_dir=OUTPUT_DIR,
    save_total_limit=3,
    load_best_model_at_end=True,
    report_to="tensorboard"
)

data_collator = transformers.DataCollatorForSeq2Seq(
    tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
)


trainer = transformers.Trainer(
    model=model,
    train_dataset=train_data,
    eval_dataset=val_data,
    args=training_arguments,
    data_collator=data_collator
)

model.config.use_cache = False
old_state_dict = model.state_dict
model.state_dict = (
    lambda self, *_, **__: get_peft_model_state_dict(
        self, old_state_dict()
    )
).__get__(model, type(model))

#La siguiente linea genera error. Para corregirlo: https://github.com/huggingface/transformers/issues/27397
#model = torch.compile(model)
print("Started at: ", datetime.now().strftime("%H:%M:%S"))
trainer.train()
print("Finished at: ", datetime.now().strftime("%H:%M:%S"))

trainer.save_model("C:/Users/rafit/OneDrive/Escritorio/CODIGOS-VSC/OctavoSemestre/SistemasInteligentes/Corte2/Modelo")