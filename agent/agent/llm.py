from __future__ import annotations
import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from agent.config import model_cfg


def build_llm(cfg: dict, model_name: str | None = None):
    load_dotenv(cfg["secrets_file"])
    m = model_cfg(cfg, model_name)

    if m.get("base_url"):
        return ChatOpenAI(
            base_url=m["base_url"],
            model=m["deployment"],
            api_key="EMPTY",
            timeout=float(cfg.get("llm_timeout_s", 120)),
            max_retries=int(cfg.get("llm_max_retries", 3)),
        )

    key = os.environ.get(cfg["api_key_env"])
    if not key:
        raise RuntimeError(f"{cfg['api_key_env']} not set — check {cfg['secrets_file']} is readable")
    return AzureChatOpenAI(
        azure_endpoint=cfg["azure_endpoint"],
        azure_deployment=m["deployment"],
        api_version=m["api_version"],
        api_key=key,
        timeout=float(cfg.get("llm_timeout_s", 120)),
        max_retries=int(cfg.get("llm_max_retries", 3)),
    )
