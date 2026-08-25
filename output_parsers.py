import os
from crewai import Agent, Task, Crew, LLM
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Initialize the Gemini LLM
# Pro tip: Use a lower temperature (e.g., 0.1 or 0.2) when you want strict, structured data!
gemini_llm = LLM(
    model="gemini-2.5-flash",
    api_key=api_key,
    temperature=0.2 
)

# ---------------------------------------------------------
# 1. Define the Expected Output Structure using Pydantic
# ---------------------------------------------------------
# Pydantic models act as both the schema validator and the output parser for CrewAI.
class BookRecommendation(BaseModel):
    title: str = Field(description="The title of the recommended book.")
    author: str = Field(description="The author of the book.")
    reason_for_recommendation: str = Field(description="A short sentence explaining why this book is recommended.")

class RecommendationList(BaseModel):
    category: str = Field(description="The genre or category of the books.")
    books: List[BookRecommendation] = Field(description="A list of exactly 3 book recommendations.")

# ---------------------------------------------------------
# 2. Create the Agent
# ---------------------------------------------------------
librarian_agent = Agent(
    role="Expert Librarian",
    goal="Recommend the best books based on specific genres and output them in a strict format.",
    backstory="You have read thousands of books and excel at giving structured, highly accurate book recommendations.",
    llm=gemini_llm,
    verbose=True
)

# ---------------------------------------------------------
# 3. Create the Task and attach the Pydantic parser
# ---------------------------------------------------------
recommendation_task = Task(
    description="Recommend 3 highly-rated Science Fiction books.",
    expected_output="A structured list of 3 sci-fi book recommendations.",
    agent=librarian_agent,
    output_pydantic=RecommendationList # <--- This enforces output validation and parsing!
)

# ---------------------------------------------------------
# 4. Assemble and run the Crew
# ---------------------------------------------------------
my_crew = Crew(
    agents=[librarian_agent],
    tasks=[recommendation_task],
    verbose=True
)

if __name__ == "__main__":
    print("Starting Crew execution...")
    print("The agent is instructed to output its answer matching our exact Pydantic schema.")
    
    # Run the crew
    result = my_crew.kickoff()
    
    print("\n######################")
    print("RAW OUTPUT TYPE:", type(result.pydantic))
    print("PARSED RESULT:")
    
    # Because we used output_pydantic, CrewAI gives us back a fully parsed Python object 
    # instead of just a raw string!
    if result.pydantic:
        parsed_data = result.pydantic
        print(f"\nCategory: {parsed_data.category}")
        for idx, book in enumerate(parsed_data.books, 1):
            print(f"\n{idx}. {book.title} by {book.author}")
            print(f"   Why: {book.reason_for_recommendation}")
    else:
        # Fallback in case the LLM completely failed to follow the schema
        print(result.raw)
