from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, MessagesState, START, END

llm = ChatOllama(model="qwen3:8b", temperature=0)

def chat(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("chat", chat)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)
graph = builder.compile()