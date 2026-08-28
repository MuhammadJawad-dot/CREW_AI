import os
import logging
from crewai import Agent, Task, Crew, LLM
from crewai.tasks.task_output import TaskOutput
from dotenv import load_dotenv

# ---------------------------------------------------------
# 1. Setup Logging Configuration
# ---------------------------------------------------------
# This configures Python's built-in logging to write to both the console
# and a file named "crew_execution.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("crew_execution.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("CrewAICallbacks")

# ---------------------------------------------------------
# 2. Define Custom Callbacks
# ---------------------------------------------------------
def agent_step_callback(step_output):
    """
    Called after an agent completes a reasoning step (thought/tool execution).
    """
    logger.info("=== AGENT STEP COMPLETED ===")
    # step_output contains the agent's intermediate thought process or tool usage
    logger.info(f"Step Output: {step_output}")
    logger.info("============================")

def task_completed_callback(task_output: TaskOutput):
    """
    Called when a task finishes execution.
    It receives a TaskOutput object containing the final result.
    """
    logger.info("=== TASK COMPLETED ===")
    logger.info(f"Agent associated with task: {task_output.agent}")
    logger.info(f"Final Task Output: {task_output.raw}")
    logger.info("======================")


# ---------------------------------------------------------
# 3. Setup CrewAI Components
# ---------------------------------------------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

gemini_llm = LLM(
    model="gemini-2.5-flash",
    api_key=api_key,
    temperature=0.7
)

# Initialize the Agent, attaching our custom step_callback
researcher = Agent(
    role="Tech Researcher",
    goal="Research the latest advancements in quantum computing.",
    backstory="You are a brilliant researcher who loves summarizing complex technical topics.",
    llm=gemini_llm,
    verbose=True,
    step_callback=agent_step_callback  # <--- Attach the step callback here!
)

# Initialize the Task, attaching our custom task completion callback
research_task = Task(
    description="Provide a single sentence explaining what quantum superposition is.",
    expected_output="A one-sentence summary of quantum superposition.",
    agent=researcher,
    callback=task_completed_callback  # <--- Attach the task callback here!
)

my_crew = Crew(
    agents=[researcher],
    tasks=[research_task],
    verbose=True
)

if __name__ == "__main__":
    logger.info("Starting Crew Execution...")
    result = my_crew.kickoff()
    logger.info("Crew Execution Finished.")
    
    print("\nCheck the 'crew_execution.log' file to see your custom callbacks in action!")
