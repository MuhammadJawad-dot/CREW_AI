import os
from crewai import Agent, Task, Crew, Process, LLM
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Initialize the Gemini LLM for the worker agents
gemini_llm = LLM(
    model="gemini-2.5-flash",
    api_key=api_key,
    temperature=0.7
)

# Initialize a manager LLM. 
# In hierarchical processes, the manager automatically delegates tasks to co-workers and reviews their work.
manager_llm = LLM(
    model="gemini-2.5-flash",
    api_key=api_key,
    temperature=0.7
)

# 1. Create specialized worker agents
researcher = Agent(
    role="Senior Market Researcher",
    goal="Gather comprehensive information about the AI startup ecosystem.",
    backstory="You are a veteran researcher who excels at finding niche information about startups.",
    llm=gemini_llm,
    verbose=True
)

writer = Agent(
    role="Content Writer",
    goal="Write engaging blog posts based on provided research.",
    backstory="You are an expert tech writer who turns dry research into compelling narratives.",
    llm=gemini_llm,
    verbose=True
)

# 2. Define the tasks
# Notice how we can still assign default agents, but the Manager will ultimately 
# decide how to delegate and orchestrate the execution.
research_task = Task(
    description="Research the top 3 emerging trends in the AI startup ecosystem for the current year.",
    expected_output="A bulleted list of the top 3 trends with a brief description for each.",
    agent=researcher
)

writing_task = Task(
    description="Based on the research about AI startup trends, write a short, engaging 2-paragraph blog post.",
    expected_output="A 2-paragraph blog post summarizing the trends.",
    agent=writer
)

# 3. Assemble the Crew with a Hierarchical Process
# We set process=Process.hierarchical and provide a manager_llm.
# CrewAI will dynamically create a manager agent to oversee the execution.
my_crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.hierarchical, # <--- Setting the process to hierarchical
    manager_llm=manager_llm,      # <--- Supplying the LLM for the automatic manager
    verbose=True
)

if __name__ == "__main__":
    print("Starting Hierarchical Crew execution...")
    print("A Manager agent will automatically oversee the process, delegating the research and writing tasks.")
    result = my_crew.kickoff()
    
    print("\n######################")
    print("FINAL RESULT:")
    print(result)
