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
researcher = Agent(
    role="Senior Tech Researcher",
    goal="Uncover the latest trends in Artificial Intelligence",
    backstory="You are a veteran tech analyst who loves explaining complex topics simply.",
    llm=gemini_llm,
    verbose=True
)

# Task 1: Research a topic
research_task = Task(
    description="Research the current state of AI agents and provide 3 key findings.",
    expected_output="A list of 3 key findings about AI agents.",
    agent=researcher
)

# Task 2: Write a summary based on the research
# The agent uses Short-Term Memory to recall the findings from Task 1
summary_task = Task(
    description="Based on the 3 findings from the previous task, write a concise 1-paragraph summary.",
    expected_output="A 1-paragraph summary on AI agents.",
    agent=researcher
)

# Assemble the Crew with memory enabled
# Setting memory=True automatically enables Short-Term Memory using ChromaDB
# Short-Term Memory acts as the agent's 'working memory' during this execution
my_crew = Crew(
    agents=[researcher],
    tasks=[research_task, summary_task],
    verbose=True,
    memory=True, # <--- This enables Short-Term Memory
    embedder={
        "provider": "google-generativeai",
        "config": {
            "api_key": api_key,
            "model": "models/text-embedding-004"
        }
    }
)

# Run it
print("Starting Crew execution...")
print("The agent will use Short-Term Memory to remember Task 1's findings while executing Task 2.")
result = my_crew.kickoff()

print("######################")
print("FINAL RESULT:")
print(result)