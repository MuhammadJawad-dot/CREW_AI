import os
from crewai import Agent, Task, Crew, Process, LLM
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

# 1. Define Agents
product_manager = Agent(
    role="Product Manager",
    goal="Define clear and comprehensive software requirements.",
    backstory="You are an experienced PM who understands user needs and translates them into actionable engineering specs.",
    llm=gemini_llm,
    verbose=True
)

senior_engineer = Agent(
    role="Senior Software Engineer",
    goal="Write clean, efficient, and well-documented code based on requirements.",
    backstory="You are a 10x developer proficient in Python and software architecture.",
    llm=gemini_llm,
    verbose=True
)

qa_engineer = Agent(
    role="Quality Assurance Engineer",
    goal="Review code to ensure it meets requirements, is bug-free, and adheres to best practices.",
    backstory="You are a meticulous QA engineer with a sharp eye for edge cases and potential bugs.",
    llm=gemini_llm,
    verbose=True
)

# 2. Define Tasks with dependencies (context)
# Task 1: Generate Specs
spec_task = Task(
    description="Create a technical specification for a simple 'To-Do List' CLI application in Python.",
    expected_output="A markdown document detailing the features, classes, and functions required for the CLI app.",
    agent=product_manager
)

# Task 2: Write Code
# Using 'context' to explicitly pass the output of spec_task to code_task
code_task = Task(
    description="Write the Python code for the 'To-Do List' CLI app based on the provided specifications.",
    expected_output="Complete, runnable Python code for the application.",
    agent=senior_engineer,
    context=[spec_task] # Depends on the output of spec_task
)

# Task 3: Review Code
review_task = Task(
    description="Review the generated Python code against the initial specifications. Point out any bugs, edge cases, or deviations from the spec.",
    expected_output="A code review report with suggestions for improvement, or an approval if the code is perfect.",
    agent=qa_engineer,
    context=[spec_task, code_task] # Depends on both the spec and the code
)

# 3. Assemble the Crew
# Process.sequential runs tasks one after another, respecting the context dependencies
dev_crew = Crew(
    agents=[product_manager, senior_engineer, qa_engineer],
    tasks=[spec_task, code_task, review_task],
    process=Process.sequential,
    verbose=True
)

if __name__ == "__main__":
    print("Starting Complex Pipeline Execution...")
    print("Pipeline: Product Manager (Specs) -> Senior Engineer (Code) -> QA Engineer (Review)")
    result = dev_crew.kickoff()
    
    print("\n######################")
    print("FINAL RESULT (QA Report):")
    print(result)
