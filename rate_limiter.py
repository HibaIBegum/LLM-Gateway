import time

# Hardcoded test users for v0 - no real auth yet
USERS = {
    "alice":{"capacity":200,"refill_period_seconds":3600},
    "bob":{"capacity":200,"refill_period_seconds":3600},

}
# In-memory state: user_id -> {"tokens":float, "last_refill":float}
_buckets : dict[str,dict]={}

def _get_bucket(user_id:str) ->dict:
    if user_id not in _buckets:
        capacity = USERS[user_id]["capacity"]
        _buckets[user_id]={"tokens":capacity,"last_refill":time.monotonic()}
    return _buckets[user_id]

def _refill(user_id:str):
    bucket = _get_bucket(user_id)
    config = USERS[user_id]
    now = time.monotonic()
    elapsed = now - bucket["last_refill"]

    refill_rate = config["capacity"] / config["refill_period_seconds"] #tokens/sec
    bucket["tokens"] = min(config["capacity"], bucket["tokens"] + elapsed * refill_rate)
    bucket["last_refill"] = now

def check_and_reserve(user_id: str , reserve_amount: int)-> tuple[bool, dict]:
    if user_id not in USERS:
        raise KeyError(f"Unknown user_id : {user_id}")

    _refill(user_id)
    bucket = _get_bucket(user_id)

    if bucket["tokens"] >= reserve_amount:
        bucket["tokens"] -= reserve_amount
        return True, bucket
    return False, bucket

def refund(user_id: str, amount:int):
    bucket = _get_bucket(user_id)
    capacity = USERS[user_id]["capacity"]
    bucket["tokens"] = min(capacity, bucket["tokens"] + amount)
