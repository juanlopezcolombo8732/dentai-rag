from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import os
import requests

from langchain.document_loaders import TextLoader
from langchain.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA

load_dotenv()
app = Flask(__name__)
CORS(app)

print("📄 Cargando documentos RAG...")
docs = []
data_folder = "data"
for filename in os.listdir(data_folder):
    if filename.endswith(".txt"):
        loader = TextLoader(os.path.join(data_folder, filename))
        docs.extend(loader.load())

embeddings = OpenAIEmbeddings()
db = FAISS.from_documents(docs, embeddings)

qa_chain = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model="gpt-4", temperature=0.4),
    retriever=db.as_retriever(),
    return_source_documents=False
)

# --- Función para construir el prompt ---


def build_prompt(data: dict) -> str:
    prompt = "📋 Evaluá este caso clínico:\n\n"
    prompt += f"- Probabilidad promedio de gingivitis detectada: {data['probability_gingivitis_avg']:.2%}\n\n"

    prompt += "🧾 Factores del formulario clínico:\n"
    for key, value in data["form_qa"].items():
        prompt += f"- {key.replace('_', ' ').capitalize()}: {value}\n"

    prompt += "\n🔎 Otras condiciones detectadas por el modelo:\n"
    for condition, prob in data['other_conditions_probs'].items():
        prompt += f"- {condition}: {prob:.2%}\n"

    prompt += "\n🔍 En base al análisis del caso y la base de conocimiento odontológica, generá un diagnóstico completo y recomendaciones personalizadas."
    return prompt

# --- Endpoint principal ---
@app.route("/diagnostico", methods=["POST"])
def diagnostico():
    data = request.get_json()

    form = data.get("form")
    image_b64 = data.get("image_b64", "")

    if not form:
        return jsonify({"error": "Falta el formulario clínico"}), 400

    try:
        print("🌐 Consultando API Gateway / SageMaker...")
        API_URL = "https://oxomj2gcw9.execute-api.sa-east-1.amazonaws.com/test/modelresponse"  

        sagemaker_response = requests.post(API_URL, json={
            "form": form,
            "image_b64": image_b64
        }).json()

        print("✅ Respuesta recibida del modelo")

        prompt = build_prompt(sagemaker_response)
        output = qa_chain.invoke(prompt)

        return jsonify({
            "diagnostico": output["result"],
            "input_form": sagemaker_response["form_qa"],
            "gingivitis_prob": sagemaker_response["probability_gingivitis_avg"],
            "otras_condiciones": sagemaker_response["other_conditions_probs"]
        })

    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print("❌ Error al procesar:", e)
        print(error_trace)
        return jsonify({
                "error": str(e),
                "trace": error_trace
        }), 500



# --- Iniciar servidor ---
if __name__ == "__main__":
    app.run(host='0.0.0.0',debug=True, port=5000)
