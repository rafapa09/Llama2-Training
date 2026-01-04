import requests
import torch

from transformers import LlamaForCausalLM, AutoTokenizer, GenerationConfig
from transformers import LlamaForCausalLM, AutoTokenizer
from peft import PeftModel
from pyngrok import ngrok
from flask import Flask, request
from twilio.twiml.messaging_response import Message, MessagingResponse
from twilio.rest import Client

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
    prompt = f"### Instruction:\n{instruction}\n\n"
    if input:
        prompt += f"### Input:\n{input}\n\n"
    prompt += "### Response:\n"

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
            max_new_tokens=150
        ),
        return_dict_in_generate=True,
        output_scores=True
    )

    # Decodificar la salida
    response = tokenizer.decode(generation_output.sequences[0], skip_special_tokens=True)
    return response.split("### Response:")[-1].strip()  # Retorna solo la respuesta generada

# Ejemplo de uso

ngrok_key =  "***"
port= 5000


ngrok.set_auth_token(ngrok_key)
ngrok.connect(port).public_url
print(ngrok.connect(port).public_url)

def sendWhatsAppMessage(message, media_url):
  account_sid = '***'
  auth_token = '***'
  client = Client(account_sid, auth_token)
  message = client.messages.create(
    body=message,
    #media_url=[media_url],  #https://www.twilio.com/docs/whatsapp/tutorial/send-and-receive-media-messages-whatsapp-python
    from_='whatsapp:+***',
    to='whatsapp:+***'
  )

app = Flask(__name__)

@app.route('/bot', methods=['POST'])
def bot():
    incoming_msg = request.values.get('Body', '').lower()
    print("\n===========================")
    print("MENSAJE RECIBIDO: ", incoming_msg)
    print("===========================")

    response_text = generate("Ingresa las características del producto que quieres buscar.", incoming_msg)

    print("\n===========================")
    print("MENSAJE ENVIADO: ", response_text)
    print("===========================")
    sendWhatsAppMessage(response_text, None)

    return "OK"


if __name__ == '__main__':
    app.run()
    