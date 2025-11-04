# 🦷 DentAI - RAG Demo

Este proyecto implementa un prototipo de sistema de diagnóstico odontológico basado en **Retrieval-Augmented Generation (RAG)**.  
Combina modelos de visión y tabulares alojados en Amazon SageMaker con un motor de generación de lenguaje natural (OpenAI) para elaborar informes clínicos personalizados.

## 🚀 Tecnologías
- Python 3.10
- Flask
- LangChain + OpenAI
- Amazon SageMaker Runtime
- AWS Lambda + API Gateway
- FAISS Vector Store

## ⚙️ Estructura
- `app.py`: servidor Flask y endpoints.
- `rag_test.py`: módulo de pruebas RAG y construcción de prompts.
- `data/`: corpus de conocimiento odontológico.
- `requirements.txt`: dependencias necesarias.
- `Dockerfile`: configuración para despliegue en contenedor.

## 🔒 Seguridad
El archivo `.env` contiene las claves de API y **no debe subirse al repositorio**.
