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

# 1. Define Agents
researcher = Agent(
    role="Financial Researcher",
    goal="Gather financial data and news about a specific company.",
    backstory="You are an expert financial analyst skilled at finding raw financial data and recent news.",
    llm=gemini_llm,
    verbose=True
)

analyst = Agent(
    role="Data Analyst",
    goal="Analyze raw financial data and identify key trends.",
    backstory="You are a data wiz who can spot trends in raw numbers and summarize complex data points.",
    llm=gemini_llm,
    verbose=True
)

writer = Agent(
    role="Financial Journalist",
    goal="Write an engaging article based on financial analysis.",
    backstory="You write compelling financial newsletters that summarize complex trends for everyday investors.",
    llm=gemini_llm,
    verbose=True
)

# 2. Define Tasks with explicit context sharing
# Task 1: Research (produces initial raw data)
research_task = Task(
    description="Research recent news and financial performance metrics for 'Apple Inc.' over the last quarter.",
    expected_output="A bulleted list of raw financial metrics and 3 major news headlines.",
    agent=researcher
)

# Task 2: Analysis (consumes output from Task 1)
# By setting context=[research_task], we pass the exact output of the research_task to the analyst
# human_input=True pauses execution here to ask for your review and feedback before proceeding!
analysis_task = Task(
    description="Analyze the provided financial data and news to determine the overall market sentiment (Bullish, Bearish, or Neutral).",
    expected_output="A brief analytical summary stating the sentiment and the top 2 reasons why.",
    agent=analyst,
    context=[research_task],
    human_input=True
)

# Task 3: Writing (consumes output from Task 1 and Task 2)
# We can pass multiple previous tasks as context!
writing_task = Task(
    description="Write a 3-paragraph newsletter article for retail investors. Use the raw data for facts, and the analysis for the narrative.",
    expected_output="A 3-paragraph financial newsletter article.",
    agent=writer,
    context=[research_task, analysis_task]
)

# 3. Assemble the Crew
# Even in sequential mode, `context` guarantees that specific task outputs 
# are explicitly formatted and injected into the prompt of the dependent task.
financial_crew = Crew(
    agents=[researcher, analyst, writer],
    tasks=[research_task, analysis_task, writing_task],
    verbose=True
)

if __name__ == "__main__":
    print("Starting Context Sharing Pipeline Execution...")
    print("Pipeline Flow: Researcher -> (context) -> Analyst -> (context) -> Writer")
    result = financial_crew.kickoff()
    
    print("\n######################")
    print("FINAL RESULT (Newsletter Article):")
    print(result)
