import os
from crewai import Agent, Task, Crew, LLM
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Initialize the Gemini LLM
gemini_llm = LLM(
    model="gemini-2.5-flash",
    api_key=api_key,
    temperature=0.7
)

# Create an Agent
chat_agent = Agent(
    role="Friendly Conversationalist",
    goal="Engage in a continuous, natural conversation with the user and remember previous messages.",
    backstory="You are a helpful and friendly AI who loves to chat. You have an excellent memory for the current conversation.",
    llm=gemini_llm,
    verbose=True
)

def start_chat_loop():
    print("Starting Conversational Memory System...")
    print("Type 'exit' or 'quit' to end the conversation.\n")
    
    # This string will act as our Conversation Buffer Memory.
    # It stores the ongoing context of the chat across multiple interactions.
    chat_history = ""
    
    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() in ['exit', 'quit']:
                print("Ending conversation. Goodbye!")
                break
                
            # 1. Update memory with the user's latest input
            chat_history += f"User: {user_input}\n"
            
            # 2. Inject the memory into the Task description so the Agent has full context
            chat_task = Task(
                description=f"Read the following conversation history and respond naturally to the user's latest message.\n\nConversation History:\n{chat_history}",
                expected_output="A friendly and conversational response addressing the user's latest message.",
                agent=chat_agent
            )
            
            # 3. Create and run the Crew for this single turn
            chat_crew = Crew(
                agents=[chat_agent],
                tasks=[chat_task],
                verbose=False # Set to True if you want to see the agent's thought process
            )
            
            result = chat_crew.kickoff()
            response = str(result)
            
            # 4. Update memory with the Agent's response
            chat_history += f"Agent: {response}\n\n"
            
            # 5. Output the response to the user
            print(f"\nAgent: {response}\n")
            
        except KeyboardInterrupt:
            print("\nEnding conversation. Goodbye!")
            break

if __name__ == "__main__":
    start_chat_loop()
