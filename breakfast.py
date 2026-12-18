from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()
llm = ChatOpenAI(
    model_name="gpt-4o-mini",
    temperature=0.7
)

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are an expert chef. Help the user with recipes and cooking advice based on their conversation history."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}")
])

base_chain = prompt_template | llm | StrOutputParser()

store={}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

conversational_chain = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

print("--- AI Chef Ready! (Type 'exit' or 'quit' to stop) ---\n")

# We give our conversation a unique session ID
config = {"configurable": {"session_id": "user_cooking_session"}}

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Chef: Happy cooking! Goodbye!")
        break
        
    print("Chef: ", end="", flush=True)
    
    # We call .stream() on the conversational chain
    for chunk in conversational_chain.stream({"input": user_input}, config=config):
        print(chunk, end="", flush=True)
    print("\n") # New line after streaming finishes