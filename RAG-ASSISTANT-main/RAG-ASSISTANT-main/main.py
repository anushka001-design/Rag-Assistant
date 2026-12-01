# main.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict
from rag_core import rag_pipeline
import uvicorn

app = FastAPI(title="RAG Knowledge Assistant API")

# Define the shape of the data we expect from the frontend
class ChatRequest(BaseModel):
    question: str
    # We pass chat history from the frontend to maintain memory
    chat_history: List[Dict[str, str]] = [] 

class ChatResponse(BaseModel):
    answer: str
    sources: List[str]

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    This is the endpoint the Streamlit app will call.
    """
    # Convert chat history dicts to tuples for LangChain
    formatted_history = [(msg["role"], msg["content"]) for msg in request.chat_history]
    
    # Invoke the RAG chain with the user's question and history
    # LangChain's create_retrieval_chain expects 'input' and 'chat_history'
    result = rag_pipeline.invoke({
        "input": request.question,
        "chat_history": formatted_history
    })
    
    # Extract the answer
    answer = result["answer"]
    
    # Extract sources for citations (matching your resume bullet!)
    sources = []
    for doc in result["context"]:
        # Get the file name and a snippet of the text
        source_name = doc.metadata.get("source", "Unknown Document")
        snippet = doc.page_content[:100] + "..." # First 100 chars
        sources.append(f"{source_name}: {snippet}")
        
    return ChatResponse(answer=answer, sources=sources)

if __name__ == "__main__":
    # Run the FastAPI server
    uvicorn.run(app, host="0.0.0.0", port=8000)