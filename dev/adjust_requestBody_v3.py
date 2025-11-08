import json
from pydantic import BaseModel
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI
from langchain_core.prompts.prompt import PromptTemplate
import os

# Pydantic model for request body
class CandidateEvaluationRequest(BaseModel):
    assessment_question: str
    answer: str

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

        Strength: A comprehensive analysis of the candidate's performance based on their response to specific questions or tasks. Focuses on assessing various aspects such as understanding, creativity, problem-solving skills, and expertise in the relevant domain. The strength evaluation examines the candidate's proficiency in executing the required tasks or providing solutions to challenges.

        Weakness: Identify areas of deficiency by examining the candidate's response to questions or tasks, noting lack of experience, skill gaps, or errors. Evaluate limitations hindering effectiveness.

        Recommendation: Assess the Strength and Weaknesses identified, and elaborate on whether or not this candidate is suitable for the role. Be strict and critical.

        Only return the JSON formatted response for Strength, Weakness and Recommendation. Do not provide any nested JSON.
        """)

    # chain = LLMChain(llm=llm, prompt=Prompt)
    chain = LLMChain(llm=llm, prompt=Prompt)
    result = chain.run(assessment_question=assessment_question, answer=answer)

    return result

# Lambda handler function
def lambda_handler(event, context):
    try:
        # Directly parse the event assuming it contains the necessary keys
        candidate_request = CandidateEvaluationRequest(**event)
        
        # Evaluate the candidate
        result = evaluate_candidate(candidate_request.assessment_question, candidate_request.answer)
        
        # Create the response
        response = CandidateEvaluationResponse(result=result)
        
        # Return the response in the expected format
        return {
            "statusCode": 200,
            "body": response.json()
        }
    except Exception as e:
        # Debug: Print the error
        print("Error:", str(e))
        return {
            "statusCode": 500,
            "body": json.dumps({"detail": str(e)})
        }

"""
Postman sends the body in the following format

body:
{
    {
        "assessment_question": "What are the key principles of object-oriented programming?",
        "answer": "The key principles are encapsulation, inheritance, and polymorphism."
    }
}

repurpose the lambda handler to cater for this
"""