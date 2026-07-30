REFUSAL_PHRASES = [
    "i cannot help with that",
    "i can't help with that",
    "i'm not able to help with that",
    "i cannot assist with that",
    "as an ai language model",
]

def is_low_quality(response_text:str, stop_reason:str, min_length:int =10) -> tuple[bool, str | None]:
    """
    
    Heuristic quality check. Returns (is_low_quality, reason).
    reason is None when the response passes.
    
    """
    text = response_text.strip()
    if not text:
        return True, "empty_response"

    if stop_reason =="max_tokens":
        return True, "truncated"

    if len(text) < min_length:
        return True, "too_short"
    lowered = text.lower()
    for pharse in REFUSAL_PHRASES:
        if pharse in lowered:
            return True, "refusal_detected"

    return False, None
    