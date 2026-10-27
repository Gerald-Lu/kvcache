"""Model ID and pinned revision"""
import os

DEFAULT_MODEL = "NousResearch/Meta-Llama-3-8B-Instruct"
PINNED = {DEFAULT_MODEL: "53346005fb0ef11d3b6a83b12c895cca40156b6c"}


def model_revision(mid):
    # exact hash needed offline
    return os.environ.get("KV_MODEL_REVISION") or PINNED.get(mid)
