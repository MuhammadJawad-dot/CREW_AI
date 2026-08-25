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
# Entity Memory helps this agent keep track of specific entities (people, companies, places) it encounters.
data_extractor = Agent(
    role="Data Extractor",
    goal="Extract and remember facts about specific entities (e.g., people, organizations).",
    backstory="You are a meticulous data analyst. You read texts and carefully catalog facts about specific entities.",
    llm=gemini_llm,
    verbose=True
)

# Task 1: Provide some dense text about an entity (e.g., a fictitious company)
# CrewAI will automatically map the entities found in this text.
extract_task = Task(
    description="Analyze this text: 'Globex Corporation is a multinational conglomerate led by CEO Hank Scorpio. It was founded in 1996 and is headquartered in Cypress Creek.' Identify the key entities and facts.",
    expected_output="A list of identified entities and associated facts.",
    agent=data_extractor
)

# Task 2: Ask a question that requires knowledge of those entities
# The agent will rely on its Entity Memory to recall the facts about the specific entities.
recall_task = Task(
    description="Who is the CEO of the company founded in 1996, and where is it headquartered?",
    expected_output="The name of the CEO and the headquarters location.",
    agent=data_extractor
)

# Assemble the Crew with memory enabled
# memory=True enables Entity Memory. CrewAI will automatically extract and store entities 
# (like 'Globex Corporation' or 'Hank Scorpio') and their relations using vector embeddings.
my_crew = Crew(
    agents=[data_extractor],
    tasks=[extract_task, recall_task],
    verbose=True,
    memory=True, # <--- This enables Entity Memory (along with Short-Term and Long-Term)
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
    print("The agent is configured with Entity Memory. It will extract and remember facts about 'Globex Corporation' to answer the follow-up question.")
    
    # Note: Execution may fail on Windows systems with strict AppLocker policies 
    # preventing the pyarrow DLL from loading (a dependency of LanceDB).
    try:
        result = my_crew.kickoff()
        print("\n######################")
        print("FINAL RESULT:")
        print(result)
    except Exception as e:
        print(f"\nExecution stopped due to a known environment restriction: {e}")
