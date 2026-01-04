import torch
from transformers import LlamaForCausalLM, AutoTokenizer, GenerationConfig
from transformers import LlamaForCausalLM, AutoTokenizer
from peft import PeftModel




BASE_MODEL = "4i-ai/Llama-2-7b-alpaca-es"  # Modelo base usado en el entrenamiento
MODEL_PATH = "C:/Users/rafit/OneDrive/Escritorio/CODIGOS-VSC/OctavoSemestre/SistemasInteligentes/Corte2/Copia"
OFFLOAD_DIR = "C:/Users/rafit/OneDrive/Escritorio/CODIGOS-VSC/OctavoSemestre/SistemasInteligentes/Corte2/Copia/offload"

# 1️⃣ Cargar el modelo base
model = LlamaForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",  # Mapea automáticamente las capas
    offload_folder=OFFLOAD_DIR  # Offloading a CPU si no hay suficiente VRAM
)

# 2️⃣ Cargar pesos ajustados con PEFT (LoRA)
#model = PeftModel.from_pretrained(model, MODEL_PATH, offload_dir=OFFLOAD_DIR)

# 3️⃣ Cargar el tokenizer
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

print("Modelo cargado correctamente.")
model.eval()  # Poner el modelo en modo evaluación

# Cargar el tokenizer
TOKENIZER_PATH = "4i-ai/Llama-2-7b-alpaca-es"
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

def generate(instruction, input=None):
    """
    Genera una respuesta del modelo en base a una instrucción y entrada opcional.
    """
    # Formatear el prompt
    if input is not None:
        prompt = f"""### Instruction:
{instruction}

### Input:
{input}

### Response:
"""
    else:
        prompt = f"""### Instruction:
{instruction}

### Response:
"""
    
    # Tokenizar la entrada
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    input_ids = inputs["input_ids"]
    
    # Generar texto
    generation_output = model.generate(
        input_ids=input_ids,
        generation_config=GenerationConfig(
            temperature=0.01,
            top_p=0.75,
            top_k=40,
            num_beams=10,
            max_new_tokens=150  # Máximo número de tokens generados
        ),
        return_dict_in_generate=True,
        output_scores=True
    )
    
    # Decodificar la salida
    for seq in generation_output.sequences:
        output = tokenizer.decode(seq, skip_special_tokens=True)
        print(output.split("### Response:")[1].strip())

# Ejemplo de uso
print(generate("Ingresa las características del producto que quieres buscar.", "Smartphone, gama alta, cámara profesional" ))
