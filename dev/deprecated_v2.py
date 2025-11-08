from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ValidationError, Field
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI
from langchain_core.prompts.prompt import PromptTemplate
import json
from typing import Optional
import re
import os
from dotenv import load_dotenv

# Load the .env file
load_dotenv()

# Create FastAPI instance
app = FastAPI()

# Function to sanitize and escape JSON input
def sanitize_input(input_str: str) -> str:
    # Remove control characters
    sanitized_str = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', input_str)
    # Escape the string for JSON
    escaped_str = json.dumps(sanitized_str)[1:-1]
    return escaped_str

# Pydantic model for request body
class CandidateEvaluationRequest(BaseModel):
    assessment_question: str = Field(..., example="Explain the theory of relativity.")
    answer: str = Field(..., example="The theory of relativity encompasses two interrelated theories by Albert Einstein.")
    
# Pydantic model for response
class CandidateEvaluationResponse(BaseModel):
    result: str


# Evaluate candidate function
def evaluate_candidate(assessment_question, answer):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set")
    llm = ChatOpenAI(model="gpt-3.5-turbo-0125", api_key=api_key, temperature=0)
    
    Prompt = PromptTemplate(
        input_variables=["assessment_question", "answer"],
        template="""
        You are an expert teacher at Harvard. Your task is to grade the answer below in an objective manner to determine whether the candidate is suitable for a specific role. You are given the assessment question, the candidate answer, and an assessment rubric to be used as a guideline to grade the candidate. You must always follow the guideline rubric and only respond with the Strength,Weakness and Recommendation.

        Assessment Question: {assessment_question}

        Answer: {answer}

        Assessment Rubric response:

        Strength: Identify the candidate's strength based on their response to the specific question. Elaborate on your assesment from various angle such as creativity, problem-solving skills, and domain knowledge. The strength evaluation examines the candidate's proficiency in executing the required tasks or providing solutions to challenges.

        Weakness: Identify areas of deficiency by examining the candidate's response to questions or tasks, noting lack of experience, skill gaps, or errors. Evaluate limitations hindering effectiveness.

        Recommendation: Assess the Strength and Weaknesses identified, and elaborate on whether or not this candidate is suitable for the role. Be strict and critical.

        Only return the JSON formatted response for Strength, Weakness and Recommendation. Do not provide any nested JSON.
        """
    )

    # Pass the escaped values to the chain.run method
    chain = LLMChain(llm=llm, prompt=Prompt)
    result = chain.run(assessment_question=assessment_question, answer=answer)

    # Error raised that LLMChain is deprecated
    # chain = RunnableSequence(llm=llm, prompt=Prompt)
    # result = chain.invoke(assessment_question=assessment_question, answer=answer)

    return result

# Define FastAPI endpoint
@app.post("/evaluate-candidate/", response_model=CandidateEvaluationResponse)
async def evaluate_candidate_endpoint(assessment_question: str, answer: str):
    # Sanitize and escape inputs
    assessment_question = sanitize_input(assessment_question)
    answer = sanitize_input(answer)
    
    # Log sanitized inputs
    print("Sanitized Assessment Question:", assessment_question)
    print("Sanitized Answer:", answer)
    
    # Call the evaluate_candidate function
    try:
        result = evaluate_candidate(assessment_question, answer)
        return {"result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


