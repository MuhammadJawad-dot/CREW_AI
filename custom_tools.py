import os
from crewai import Agent, Task, Crew, LLM
from crewai.tools import BaseTool, tool
from pydantic import BaseModel, Field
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

# ---------------------------------------------------------
# Method 1: Using the @tool decorator (Simple approach)
# ---------------------------------------------------------
@tool("Calculate String Length")
def calculate_string_length(text: str) -> int:
    """
    Calculates and returns the length of a given string.
    Use this tool when you need to know how many characters are in a word or sentence.
    """
    # The docstring above is critical—it tells the AI *when* and *how* to use the tool.
    return len(text)


# ---------------------------------------------------------
# Method 2: Subclassing BaseTool (Advanced approach)
# ---------------------------------------------------------
# 1. Define the input schema using Pydantic (helps the LLM understand what arguments to pass)
class MultiplicationInput(BaseModel):
    number1: float = Field(..., description="The first number to multiply.")
    number2: float = Field(..., description="The second number to multiply.")

# 2. Subclass BaseTool
class MultiplicationTool(BaseTool):
    name: str = "Multiplication Tool"
    description: str = "Multiplies two numbers together and returns the result."
    args_schema: type[BaseModel] = MultiplicationInput

    def _run(self, number1: float, number2: float) -> str:
        # The _run method contains the actual logic of the tool
        result = number1 * number2
        return f"The result of multiplying {number1} by {number2} is {result}."

# Instantiate the advanced tool
multiplication_tool = MultiplicationTool()

# ---------------------------------------------------------
# Using the tools with an Agent
# ---------------------------------------------------------
math_and_text_agent = Agent(
    role="Calculator and Text Analyst",
    goal="Solve basic math problems and analyze text properties.",
    backstory="You are an assistant equipped with special tools to calculate text lengths and multiply numbers.",
    verbose=True,
    llm=gemini_llm,
    tools=[calculate_string_length, multiplication_tool] # Assign the tools to the agent!
)

# Create a task that requires the agent to use both tools
tool_task = Task(
    description="Calculate the length of the string 'Antigravity' and multiply the result by 5.5.",
    expected_output="The final multiplied number.",
    agent=math_and_text_agent
)

# Assemble and run the Crew
my_crew = Crew(
    agents=[math_and_text_agent],
    tasks=[tool_task],
    verbose=True
)

if __name__ == "__main__":
    print("Starting Crew execution...")
    print("The agent will use its custom tools to find the length of 'Antigravity' and multiply it by 5.5.")
    result = my_crew.kickoff()
    
    print("\n######################")
    print("FINAL RESULT:")
    print(result)
