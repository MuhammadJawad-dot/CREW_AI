import os
from crewai import Agent, Task, Crew, LLM
from crewai.tools import tool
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

# A flaky tool to demonstrate error recovery
@tool("Flaky API Tool")
def flaky_api_tool(query: str) -> str:
    """
    Simulates an API call that frequently fails.
    Use this tool to fetch data.
    """
    import random
    # Simulate a 70% failure rate
    if random.random() < 0.7:
        raise Exception("API Connection Timeout. Please retry.")
    return f"Success! Data for '{query}' retrieved."

# Callback function to execute after task completion (or failure context)
def task_completion_callback(task_output):
    print(f"\n[CALLBACK LOGGER] Task Completed!")
    print(f"[CALLBACK LOGGER] Output snippet: {task_output.raw[:50]}...\n")


# 1. Define Agent with Error Recovery configurations
resilient_agent = Agent(
    role="Resilient Data Fetcher",
    goal="Fetch data using a highly unstable API.",
    backstory="You are a persistent agent who never gives up, even when APIs fail.",
    llm=gemini_llm,
    verbose=True,
    tools=[flaky_api_tool],
    
    # --- ERROR RECOVERY MECHANISMS ---
    max_iter=10,             # Max iterations before the agent gives up (prevents infinite loops)
    max_execution_time=60,   # Max execution time in seconds
    max_rpm=10               # Max requests per minute to avoid rate limiting
)

# 2. Define Task
fetch_task = Task(
    description="Use the Flaky API Tool to fetch data for 'Quantum Computing'. Keep trying if it fails.",
    expected_output="The successful data string from the API.",
    agent=resilient_agent,
    callback=task_completion_callback  # Callback for monitoring
)

# 3. Assemble the Crew
recovery_crew = Crew(
    agents=[resilient_agent],
    tasks=[fetch_task],
    verbose=True
)

if __name__ == "__main__":
    print("Starting Error Recovery Demonstration...")
    
    # Wrap kickoff in a try-except block for application-level recovery
    try:
        result = recovery_crew.kickoff()
        print("\n######################")
        print("FINAL RESULT:")
        print(result)
    except Exception as e:
        print("\n[CRITICAL ERROR] The crew failed to complete its tasks.")
        print(f"Error Details: {e}")
        # Here you could trigger alerts, fallback to a simpler pipeline, etc.
