from dotenv import load_dotenv
import os
load_dotenv()

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA

# --- Paso 1: Cargar documentos de conocimiento ---
print("📄 Cargando documentos...")
docs = []

data_folder = "data"
for filename in os.listdir(data_folder):
    if filename.endswith(".txt"):
        print(f"📄 Cargando: {os.path.join(data_folder, filename)}")
        loader = TextLoader(os.path.join(data_folder, filename))
        docs.extend(loader.load())

# --- Paso 2: Crear embeddings y base vectorial ---
embeddings = OpenAIEmbeddings()
db = FAISS.from_documents(docs, embeddings)

# --- Paso 3: Crear cadena RAG ---
qa_chain = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model="gpt-4", temperature=0.4),
    retriever=db.as_retriever(),
    return_source_documents=True
)

# --- Paso 4: Simular respuesta de SageMaker ---
sagemaker_response = {
    "probability_gingivitis_avg": 0.4382,
    "form_qa": {
        "age": 32,
        "sex": "m",
        "brushing_per_day": 2,
        "floss_per_week": 1,
        "gum_bleeding": "often",
        "halitosis": "moderate",
        "diabetes": False,
        "ulcers": False
    },
    "other_conditions_probs": {
        "Calculus": 0.1951,
        "Caries": 0.0024,
        "Hypodontia": 0.0008,
        "Tooth Discoloration": 0.3557,
        "Ulcers": 0.0025
    }
}

# --- Paso 5: Armar prompt a partir de SageMaker y formulario ---
def build_prompt(data: dict) -> str:
    prompt = "📋 Evaluá este caso clínico:\n\n"
    prompt += f"- Probabilidad promedio de gingivitis detectada: {data['probability_gingivitis_avg']:.2%}\n\n"

    prompt += "🧾 Factores del formulario clínico:\n"
    form = data["form_qa"]
    prompt += f"- Edad: {form['age']}\n"
    prompt += f"- Sexo: {form['sex']}\n"
    prompt += f"- Cepillados por día: {form['brushing_per_day']}\n"
    prompt += f"- Uso de hilo dental (veces por semana): {form['floss_per_week']}\n"
    prompt += f"- Sangrado de encías: {form['gum_bleeding']}\n"
    prompt += f"- Halitosis: {form['halitosis']}\n"
    prompt += f"- Diabetes: {form['diabetes']}\n"
    prompt += f"- Úlceras bucales: {form['ulcers']}\n\n"

    prompt += "🔎 Otras condiciones detectadas por el modelo:\n"
    for condition, prob in data['other_conditions_probs'].items():
        prompt += f"- {condition}: {prob:.2%}\n"

    prompt += "\n🔍 En base al análisis del caso y la base de conocimiento odontológica, generá un diagnóstico completo y recomendaciones personalizadas."
    return prompt

# --- Paso 6: Ejecutar consulta RAG ---
prompt = build_prompt(sagemaker_response)
output = qa_chain.invoke(prompt)

# --- Paso 7: Mostrar resultado ---
print("\n🧠 Diagnóstico generado:\n")
print(output["result"])
