from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from rag import load_knowledge



# -------------------------------------------------
# App
# -------------------------------------------------
app = FastAPI(title="Finance Knowledge Assistant")

# -------------------------------------------------
# Load Knowledge Base on Startup
# -------------------------------------------------
vectorstore = load_knowledge()
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# -------------------------------------------------
# Local LLM (LOW RAM – must exist in ollama list)
# -------------------------------------------------
llm = OllamaLLM(
    model="tinyllama",   
    temperature=0.1
)

# -------------------------------------------------
# Prompt (STRICT, CLEAN)
# -------------------------------------------------
prompt = PromptTemplate.from_template(
    """
You are a finance knowledge assistant for Ameriprise Financial.

Answer ONLY using the provided context.
Do NOT repeat instructions.
Do NOT add external knowledge.
If the answer is not present, say:
"This information is not available in the Ameriprise knowledge base."

Context:
{context}

Question:
{question}

Answer:
"""
)



# -------------------------------------------------
# RAG Chain
# -------------------------------------------------
chain = (
    {
        "context": lambda q: "\n".join(
            doc.page_content for doc in retriever.invoke(q)
        ),
        "question": lambda q: q
    }
    | prompt
    | llm
    | StrOutputParser()
)



# -------------------------------------------------
# UI – Ask Page
# -------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def home():
    return """
<!DOCTYPE html>
<html>
<head>
    <title>Finance Knowledge Assistant</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background: #f5f6fa;
            display: flex;
            justify-content: center;
            padding-top: 60px;
        }
        .container {
            background: white;
            padding: 30px;
            width: 600px;
            border-radius: 10px;
            box-shadow: 0 4px 10px rgba(0,0,0,0.1);
        }
        h2 {
            text-align: center;
            color: #2c3e50;
        }
        textarea {
            width: 100%;
            height: 90px;
            padding: 10px;
            font-size: 16px;
            margin-top: 15px;
        }
        button {
            margin-top: 20px;
            width: 100%;
            padding: 12px;
            background: #4B6EF5;
            color: white;
            font-size: 16px;
            border: none;
            cursor: pointer;
            border-radius: 6px;
        }
        button:hover {
            background: #3b5de0;
        }
    </style>
</head>

<body>
    <div class="container">
        <h2>Finance Knowledge Assistant</h2>

        <form method="post">
            <label><strong>Ask a question</strong></label>
            <textarea name="query" placeholder="Ask about Ameriprise trading, brokerage, insurance, loans..." required></textarea>
            <button type="submit">Get Summary</button>
        </form>
    </div>
</body>
</html>
"""

# -------------------------------------------------
# UI – Summary Page
# -------------------------------------------------
@app.post("/", response_class=HTMLResponse)
def ask_ui(query: str = Form(...)):
    try:
        answer = chain.invoke(query)
    except Exception as e:
        answer = f"Error: {str(e)}"

    return f"""
<!DOCTYPE html>
<html>
<head>
    <title>Finance Knowledge Assistant</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            background: #f5f6fa;
            display: flex;
            justify-content: center;
            padding-top: 60px;
        }}
        .container {{
            background: white;
            padding: 30px;
            width: 600px;
            border-radius: 10px;
            box-shadow: 0 4px 10px rgba(0,0,0,0.1);
        }}
        h2 {{
            text-align: center;
            color: #2c3e50;
        }}
        .question {{
            margin-top: 20px;
            color: #555;
        }}
        .answer {{
            margin-top: 20px;
            background: #f1f3f6;
            padding: 15px;
            border-radius: 6px;
        }}
        a {{
            display: block;
            margin-top: 25px;
            text-align: center;
            color: #4B6EF5;
            text-decoration: none;
        }}
    </style>
</head>

<body>
    <div class="container">
        <h2>Summary</h2>

        <div class="question">
            <strong>Question:</strong><br>
            {query}
        </div>

        <div class="answer">
            <strong>Answer:</strong><br><br>
            {answer}
        </div>

        <a href="/">← Ask another question</a>
    </div>
</body>
</html>
"""
