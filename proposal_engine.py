import json
import time
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from prompts import PROPOSAL_SYSTEM_PROMPT

class ProposalCheckSchema(BaseModel):
    missing_details_detected: bool = Field(
        description="True if major proposal elements like client name, project scope, or timeline parameters are completely absent."
    )
    clarification_question: str = Field(
        description="A professional request for clarification if metrics are missing. Leave empty if everything is provided."
    )

def extract_text_content(content) -> str:
    """ Safely extracts raw text from LangChain message content, handling strings, lists of dicts, or part objects. """
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict):
                # Handle [{'type': 'text', 'text': '...'}]
                if "text" in part:
                    text_parts.append(part["text"])
            elif hasattr(part, "text"):
                # Handle objects that have a text attribute
                text_parts.append(part.text)
            elif isinstance(part, str):
                text_parts.append(part)
        return "".join(text_parts)
    return str(content)

def invoke_llm_with_retry(llm_instance, prompt, structured_schema=None, fallback_model="gemini-3.5-flash"):
    """ Invokes LLM. If 503 or demand spike occurs, retries with backoff, then falls back to fallback_model. """
    models_to_try = [None, fallback_model]
    
    for model_name in models_to_try:
        active_llm = llm_instance
        if model_name:
            # Recreate LLM with fallback model (e.g. older stable version)
            active_llm = ChatGoogleGenerativeAI(
                model=model_name, 
                temperature=llm_instance.temperature
            )
        
        bound_runnable = active_llm
        if structured_schema:
            bound_runnable = active_llm.with_structured_output(structured_schema)
            
        retries = 3
        delay = 1.5
        for attempt in range(retries):
            try:
                return bound_runnable.invoke(prompt)
            except Exception as e:
                err_msg = str(e).lower()
                # Check for demand spikes, 503 unavailable, or rate limits
                is_demand_error = any(keyword in err_msg for keyword in ["503", "demand", "resource_exhausted", "unavailable", "rate_limit"])
                
                if is_demand_error and attempt < retries - 1:
                    time.sleep(delay)
                    delay *= 2  # Exponential backoff
                    continue
                elif is_demand_error and model_name != models_to_try[-1]:
                    # Break current loop to try the fallback model
                    break
                else:
                    # Raise the error if we are out of retries/models
                    raise e

def analyze_and_generate_proposal(user_input: str, conversation_history: str = "", vectorstore=None, pricing_context: str = "", primary_model="gemini-3.1-flash-lite", fallback_model="gemini-3.5-flash") -> str:
    """ Validates intent parameters before drafting the core structured proposal. """
    
    # Initialize our selected model instance
    llm = ChatGoogleGenerativeAI(model=primary_model, temperature=0.2)
    
    # Validation step: Check for crucial information gaps
    validation_prompt = f"""
    Analyze this request for a business proposal. Check if the client name, project scope, and basic timeline/deliverables are explicitly stated or clear from context.
    
    Conversation History context:
    {conversation_history}
    
    Current User Intake Request: "{user_input}"
    """
    
    # Enforce strict structured validation using native Gemini json_schema matching
    validation_result = invoke_llm_with_retry(llm, validation_prompt, ProposalCheckSchema, fallback_model=fallback_model)
    
    # If information gaps exist, request clarification from the user
    if validation_result.missing_details_detected:
        return validation_result.clarification_question
        
    # Query vector store for company-specific overview and terms if available (Context-Aware RAG)
    company_context = ""
    if vectorstore:
        try:
            from rag_engine import search_vectorstore
            # Search for company introduction and terms
            company_context = search_vectorstore(vectorstore, "Shining Cloud company overview introduction services terms conditions", k=4)
        except Exception as e:
            print(f"Error querying vector store for proposal context: {e}")
        
    # Generate the complete proposal draft if all information is present
    generation_prompt = f"""
    {PROPOSAL_SYSTEM_PROMPT}
    
    Based on the following request, history, company context, and pricing details, draft the business proposal using exact Markdown layout headers.
    
    Context Details (Conversation History):
    {conversation_history}
    
    Company Profile Context (RAG):
    {company_context}
    
    Pricing Calculator Context:
    {pricing_context}
    
    Request: {user_input}
    """
    
    proposal_draft = invoke_llm_with_retry(llm, generation_prompt, fallback_model=fallback_model)
    return extract_text_content(proposal_draft.content)

def generate_client_follow_up(proposal_content: str, primary_model="gemini-3.1-flash-lite", fallback_model="gemini-3.5-flash") -> str:
    """ Drafts a professional follow-up email based on the generated proposal content. """
    llm = ChatGoogleGenerativeAI(model=primary_model, temperature=0.5)
    from prompts import CLIENT_FOLLOW_UP_EMAIL_PROMPT
    prompt = CLIENT_FOLLOW_UP_EMAIL_PROMPT.format(proposal_context=proposal_content)
    response = invoke_llm_with_retry(llm, prompt, fallback_model=fallback_model)
    return extract_text_content(response.content)

def generate_scope_of_work(project_description: str, primary_model="gemini-3.1-flash-lite", fallback_model="gemini-3.5-flash") -> str:
    """ Generates a modular technical Scope of Work section based on the description. """
    llm = ChatGoogleGenerativeAI(model=primary_model, temperature=0.3)
    from prompts import SCOPE_OF_WORK_GENERATION_PROMPT
    prompt = SCOPE_OF_WORK_GENERATION_PROMPT.format(project_description=project_description)
    response = invoke_llm_with_retry(llm, prompt, fallback_model=fallback_model)
    return extract_text_content(response.content)

def transcribe_audio_query(audio_bytes: bytes, mime_type: str = "audio/wav", model: str = "gemini-3.1-flash-lite") -> str:
    """ Transcribes audio bytes using google-genai Client and the selected model. """
    import os
    from google import genai
    from google.genai import types
    
    # Initialize client
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Gemini API key is required for transcription.")
        
    client = genai.Client(api_key=api_key)
    
    # Request transcription
    try:
        response = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(
                    data=audio_bytes,
                    mime_type=mime_type
                ),
                "Provide an exact, clean transcription of the spoken words in this audio. "
                "Do not include any timestamps, time codes, or speaker labels. "
                "Respond ONLY with the clean transcribed text. Do not add any introductory or concluding comments."
            ]
        )
        return response.text.strip() if response.text else ""
    except Exception as e:
        raise RuntimeError(f"Transcription failed: {str(e)}")
