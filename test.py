import os
import requests
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. 設定
OPENAI_API_KEY = "sk-**"

OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
MODEL_PATH = "./path_to_model/intfloat/multilingual-e5-base"

PDF_FILE_PATH = "NVM-Express-Base-Specification-Revision-2.1-2024.08.05-Ratified.pdf" # 読み込みたいPDFのパス


# 2. ローカルモデルでVectorStoreを作成
embeddings = HuggingFaceEmbeddings(
    model_name=MODEL_PATH
)


# 2. PDFの読み込みと分割
# PDFを読み込んでテキストを抽出
loader = PyPDFLoader(PDF_FILE_PATH)
raw_docs = loader.load()

# PDFのテキストは長いので、検索しやすいサイズに分割する
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
documents = text_splitter.split_documents(raw_docs)


# E5モデル用に各ドキュメントの先頭に "passage: " を付与
for doc in documents:
    doc.page_content = f"passage: {doc.page_content}"


vectorstore = Chroma.from_documents(documents, embeddings)

# 3. 検索 (Local)
question = "Identifyコマンドについて教えてください"
docs = vectorstore.similarity_search(f"query: {question}", k=3)
# 検索結果を結合してコンテキストを作成
context = "\n\n".join([d.page_content for d in docs])


# 4. 回答生成 (OpenAI APIへPOST)
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {OPENAI_API_KEY}"
}

payload = {
    "model": "gpt-4o",
    "messages": [
        {"role": "system", "content": f"以下の情報を参考に質問に答えてください。\n\n{context}"},
        {"role": "user", "content": question}
    ],
    "temperature": 0.7
}

try:
    response = requests.post(OPENAI_API_URL, headers=headers, json=payload)
    response.raise_for_status() # エラーがあれば例外を発生させる
    result = response.json()
    
    print(f"質問: {question}")
    print(f"回答: {result['choices'][0]['message']['content']}")

except requests.exceptions.RequestException as e:
    print(f"APIエラーが発生しました: {e}")