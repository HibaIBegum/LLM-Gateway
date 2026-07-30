import os
from groq import AsyncGroq
from dotenv import load_dotenv
load_dotenv(override=True)
groq_client = AsyncGroq(api_key=os.environ.get("GROQ_API_KEY"))

FALLBACK_MODEL = "openai/gpt-oss-120b"

# GROQ's finish_reason (OpenAI-Style) -> Anthropic's stop_reason vocabulary

STOP_REASON_MAP ={
    "stop":"end_turn",
    "length":"max_tokens",
    "content_filter":"end_turn",
    "tool_calls":"tool_use",
}

async def call_groq_fallback(body:dict)->dict:
    """
    Takes an Anthropic-shaped request bidy, calls Groq, and returns a dict
    shaped like an anthropic messages response - so the caller of the gateway can't tell a fallback happened.
    
    """ 

    groq_response = await groq_client.chat.completions.create(
        model=FALLBACK_MODEL,
        messages=body["messages"],
        max_tokens=body.get("max_tokens",1024),
        reasoning_effort="low",
    )

    choice = groq_response.choices[0]

    return {
        "id":groq_response.id,
        "content":[{"type":"text","text":choice.message.content,"citations":None}],
        "model":body.get("model"),
        "role":"assistant",
        "stop_reason":STOP_REASON_MAP.get(choice.finish_reason, "end_turn"),
        "stop_sequence": None,
        "type":"message",
        "usage":{
            "input_tokens":groq_response.usage.prompt_tokens,
            "output_tokens":groq_response.usage.completion_tokens,
        },
    "_actual_model":FALLBACK_MODEL,
    }
