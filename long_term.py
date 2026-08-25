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
personal_assistant = Agent(
    role="Personal Assistant",
    goal="Assist the user and remember their preferences across multiple sessions.",
    backstory="You are a helpful assistant. You always try to extract and remember key details about the user for future interactions.",
    llm=gemini_llm,
    verbose=True
)

# We define a task that gives the agent some personal information.
# Because memory=True is set below, CrewAI will extract insights from this interaction
# and store them persistently in a local SQLite database for Long-Term Memory.
interaction_task = Task(
    description="The user says: 'Hi, my name is Alex and my favorite programming language is Python. Please acknowledge this and tell me a fun fact about Python.'",
    expected_output="A brief response acknowledging the user's name, favorite language, and a fun fact.",
    agent=personal_assistant
)

# Assemble the Crew with memory enabled
my_crew = Crew(
    agents=[personal_assistant],
    tasks=[interaction_task],
    verbose=True,
    memory=True, # <--- This enables Long-Term Memory (persists to SQLite by default)
    embedder={
        "provider": "google-generativeai",
        "config": {
            "api_key": api_key,
            "model": "gemini-embedding-2"
        }
    }
)

if __name__ == "__main__":
    print("Starting Crew execution...")
    print("The agent is configured with Long-Term Memory. It will save the user's name and favorite language into a local SQLite database.")
    print("Once run, you can change the task description to ask 'What is my name and favorite language?' and it will recall it from the database!")
    
    result = my_crew.kickoff()
    
    print("\n######################")
    print("FINAL RESULT:")
    print(result)
