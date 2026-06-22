"""ContextPack: Negotiated session codebook compression for LLMs."""

from contextpack.sdk import ContextPackClient, ChatResponse
from contextpack.router import ContentRouter, ContentType
from contextpack.config import settings
from contextpack.refstore import ReferenceStore, StoredRef
from contextpack.summarizer import AutoSummarizer
from contextpack.optimizer import TokenBudgetOptimizer, Strategy, BudgetPlan

__all__ = [
    "ContextPackClient",
    "ChatResponse",
    "ContentRouter",
    "ContentType",
    "settings",
    "ReferenceStore",
    "StoredRef",
    "AutoSummarizer",
    "TokenBudgetOptimizer",
    "Strategy",
    "BudgetPlan",
]
__version__ = "0.1.1"
