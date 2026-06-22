"""Eval datasets for ContextPack accuracy-preservation benchmark.

Each case pairs COMPRESSIBLE content with a QUESTION and an EXPECTED answer.
The cardinal rule: the answer must be derivable from the *structural* content
(the code, the JSON values, the surviving log/stacktrace lines, the prose facts)
— NOT from the things ContextPack strips (comments, docstrings, whitespace,
duplicated log lines). That makes the baseline-vs-compressed comparison a fair
test of whether compression preserves answerability.
"""

from dataclasses import dataclass


@dataclass
class EvalCase:
    id: str
    category: str          # "code", "json", "log", "stacktrace", "long_doc", "lazy_ref"
    content: str           # the compressible content
    question: str          # question about the content
    expected: str          # expected answer (or key fact that must appear)
    scoring: str           # "contains" | "exact" | "numeric" | "judge"


CASES: list[EvalCase] = [
    # ------------------------------------------------------------------
    # CODE (6) — answers live in the code, not in comments/docstrings.
    # ------------------------------------------------------------------
    EvalCase(
        id="code_01_return_value",
        category="code",
        content='''import math

def classify_score(score):
    # This helper buckets a numeric score into a grade.
    # It is used all over the reporting pipeline.
    if score >= 90:
        return "A"
    elif score >= 80:
        return "B"
    elif score >= 70:
        return "C"
    else:
        return "F"
''',
        question="What does classify_score(85) return?",
        expected="B",
        scoring="contains",
    ),
    EvalCase(
        id="code_02_default_arg",
        category="code",
        content='''import socket

def connect(host, port=5432, timeout=30):
    """Open a database connection.

    Args:
        host: the database host
        port: the TCP port (defaults documented elsewhere)
        timeout: seconds before giving up
    """
    return Connection(host=host, port=port, timeout=timeout)
''',
        question="What is the default value of the port parameter in connect()?",
        expected="5432",
        scoring="numeric",
    ),
    EvalCase(
        id="code_03_method_name",
        category="code",
        content='''import logging

class CartService:
    """Shopping cart business logic.

    This service is the single source of truth for cart state. See the
    design doc for the rationale behind each public method below.
    """

    def add_item(self, sku, qty):
        self._items[sku] = self._items.get(sku, 0) + qty

    def remove_item(self, sku):
        self._items.pop(sku, None)

    def total_quantity(self):
        return sum(self._items.values())
''',
        question="Which method on CartService computes the sum of all item quantities? Give just the method name.",
        expected="total_quantity",
        scoring="contains",
    ),
    EvalCase(
        id="code_04_js_behavior",
        category="code",
        content='''function applyDiscount(price, code) {
  // Promo codes are case-insensitive on the frontend.
  const normalized = code.toUpperCase();
  if (normalized === "SAVE10") {
    return price * 0.9; // ten percent off
  }
  if (normalized === "HALF") {
    return price * 0.5;
  }
  return price; /* no discount */
}
''',
        question="If price is 200 and code is 'HALF', what value does applyDiscount return?",
        expected="100",
        scoring="numeric",
    ),
    EvalCase(
        id="code_05_constant",
        category="code",
        content='''import os

# Maximum number of retries before the worker gives up.
# Tuned empirically against the staging queue.
MAX_RETRIES = 7

def should_retry(attempt):
    # attempt is zero-indexed
    return attempt < MAX_RETRIES
''',
        question="How many retries does should_retry allow before returning False (the value of MAX_RETRIES)?",
        expected="7",
        scoring="numeric",
    ),
    EvalCase(
        id="code_06_loop_result",
        category="code",
        content='''from functools import reduce

def sum_even(numbers):
    """Return the sum of the even numbers in the list.

    A longer docstring that explains the obvious so reviewers are happy.
    """
    total = 0
    for n in numbers:
        if n % 2 == 0:  # only even numbers count
            total += n
    return total
''',
        question="What does sum_even([1, 2, 3, 4, 5, 6]) return?",
        expected="12",
        scoring="numeric",
    ),

    # ------------------------------------------------------------------
    # JSON (6) — values survive minification; two cases stress the
    # key-abbreviation map (description->desc, required, properties->props,
    # boolean->bool, etc.) to check the LLM still understands abbreviated keys.
    # ------------------------------------------------------------------
    EvalCase(
        id="json_01_timeout_value",
        category="json",
        content='''{
  "service": "payments",
  "retries": 3,
  "timeout": 45,
  "endpoints": {
    "charge": "/v1/charge",
    "refund": "/v1/refund"
  }
}''',
        question="What is the value of the timeout field in this config?",
        expected="45",
        scoring="numeric",
    ),
    EvalCase(
        id="json_02_nested_value",
        category="json",
        content='''{
  "database": {
    "host": "db.internal",
    "port": 5432,
    "pool": {
      "min": 2,
      "max": 20
    }
  }
}''',
        question="What is the maximum pool size (database.pool.max)?",
        expected="20",
        scoring="numeric",
    ),
    EvalCase(
        id="json_03_required_abbrev",
        category="json",
        content='''{
  "type": "object",
  "properties": {
    "username": {
      "type": "string",
      "description": "The login name chosen by the user"
    },
    "email": {
      "type": "string",
      "description": "Contact email address"
    }
  },
  "required": ["username"]
}''',
        question="In this JSON schema, is the username field required? Answer yes or no.",
        expected="yes",
        scoring="contains",
    ),
    EvalCase(
        id="json_04_description_abbrev",
        category="json",
        content='''{
  "type": "object",
  "properties": {
    "max_connections": {
      "type": "integer",
      "description": "Hard upper bound on simultaneous client sockets"
    }
  }
}''',
        question="According to its description, what does the max_connections field control?",
        expected="connections",
        scoring="contains",
    ),
    EvalCase(
        id="json_05_boolean_abbrev",
        category="json",
        content='''{
  "feature_flags": {
    "dark_mode": {
      "type": "boolean",
      "enabled": true
    },
    "beta_search": {
      "type": "boolean",
      "enabled": false
    }
  }
}''',
        question="Is the beta_search feature flag enabled? Answer true or false.",
        expected="false",
        scoring="contains",
    ),
    EvalCase(
        id="json_06_array_lookup",
        category="json",
        content='''{
  "users": [
    {"id": 1, "name": "Alice", "role": "admin"},
    {"id": 2, "name": "Bob", "role": "editor"},
    {"id": 3, "name": "Carol", "role": "viewer"}
  ]
}''',
        question="What is the role of the user named Bob?",
        expected="editor",
        scoring="contains",
    ),

    # ------------------------------------------------------------------
    # LOG (4) — repeated lines get deduped; the error line must survive.
    # ------------------------------------------------------------------
    EvalCase(
        id="log_01_single_error",
        category="log",
        content='''2026-06-20 10:00:01 INFO  Starting worker pool
2026-06-20 10:00:02 INFO  Connecting to broker
2026-06-20 10:00:02 INFO  Connecting to broker
2026-06-20 10:00:02 INFO  Connecting to broker
2026-06-20 10:00:03 INFO  Heartbeat ok
2026-06-20 10:00:03 INFO  Heartbeat ok
2026-06-20 10:00:03 INFO  Heartbeat ok
2026-06-20 10:00:04 ERROR Failed to acquire lock on resource user-42
2026-06-20 10:00:05 INFO  Retrying
2026-06-20 10:00:05 INFO  Retrying''',
        question="What resource did the worker fail to acquire a lock on? Give the resource id.",
        expected="user-42",
        scoring="contains",
    ),
    EvalCase(
        id="log_02_error_resource",
        category="log",
        content='''2026-06-20 11:15:00 DEBUG cache miss for key=abc
2026-06-20 11:15:00 DEBUG cache miss for key=abc
2026-06-20 11:15:00 DEBUG cache miss for key=abc
2026-06-20 11:15:01 WARN  high latency 820ms
2026-06-20 11:15:02 WARN  high latency 820ms
2026-06-20 11:15:03 ERROR Disk quota exceeded on volume /data
2026-06-20 11:15:04 INFO  shutting down''',
        question="Which volume hit the error in this log?",
        expected="/data",
        scoring="contains",
    ),
    EvalCase(
        id="log_03_http_status",
        category="log",
        content='''2026-06-20 09:00:00 INFO  GET /health 200
2026-06-20 09:00:01 INFO  GET /health 200
2026-06-20 09:00:02 INFO  GET /health 200
2026-06-20 09:00:03 INFO  GET /health 200
2026-06-20 09:00:04 INFO  GET /health 200
2026-06-20 09:00:10 ERROR POST /api/orders returned 503 upstream unavailable
2026-06-20 09:00:11 INFO  GET /health 200''',
        question="What HTTP status code did the POST /api/orders request return?",
        expected="503",
        scoring="numeric",
    ),
    EvalCase(
        id="log_04_timeout_count",
        category="log",
        content='''[12:00:01] INFO  job dispatcher online
[12:00:02] INFO  picked up task 8841
[12:00:02] INFO  picked up task 8841
[12:00:02] INFO  picked up task 8841
[12:00:02] INFO  picked up task 8841
[12:00:05] ERROR task 8841 timed out after 3 seconds
[12:00:06] INFO  task 8841 marked failed''',
        question="After how many seconds did task 8841 time out?",
        expected="3",
        scoring="numeric",
    ),

    # ------------------------------------------------------------------
    # STACKTRACE (3) — top/bottom frames + exception message survive.
    # ------------------------------------------------------------------
    EvalCase(
        id="stack_01_exception_type",
        category="stacktrace",
        content='''Traceback (most recent call last):
  File "app/main.py", line 12, in <module>
    run()
  File "app/main.py", line 8, in run
    process(config)
  File "app/pipeline.py", line 44, in process
    stage_one(data)
  File "app/pipeline.py", line 71, in stage_one
    value = data["missing_key"]
KeyError: 'missing_key'
''',
        question="What exception type was raised in this traceback?",
        expected="KeyError",
        scoring="contains",
    ),
    EvalCase(
        id="stack_02_zero_division",
        category="stacktrace",
        content='''Traceback (most recent call last):
  File "calc/run.py", line 30, in <module>
    main()
  File "calc/run.py", line 25, in main
    print(average(values))
  File "calc/stats.py", line 9, in average
    return total / len(values)
ZeroDivisionError: division by zero
''',
        question="What exception was raised at the bottom of this traceback?",
        expected="ZeroDivisionError",
        scoring="contains",
    ),
    EvalCase(
        id="stack_03_js_typeerror",
        category="stacktrace",
        content='''TypeError: Cannot read properties of undefined (reading 'id')
    at getUserId (/srv/app/user.js:14:22)
    at handleRequest (/srv/app/server.js:88:19)
    at processTicksAndRejections (node:internal/process/task_queues:95:5)
    at async run (/srv/app/server.js:120:3)
    at async main (/srv/app/index.js:7:3)''',
        question="In which file and at what function did this TypeError originate (the topmost stack frame)?",
        expected="user.js",
        scoring="contains",
    ),

    # ------------------------------------------------------------------
    # LONG_DOC (4) — prose compression only collapses whitespace (>500 chars);
    # embedded facts must survive verbatim.
    # ------------------------------------------------------------------
    EvalCase(
        id="doc_01_founding_year",
        category="long_doc",
        content='''The Northwind Trading Company was founded in 1847 by Elias Northwind, a former
shipbuilder who saw an opportunity in the booming spice trade. Over the following
decades the company expanded from a single warehouse on the docks to a network of
trading posts spanning three continents.    By the turn of the century it employed
more than four thousand people. The company weathered two financial panics, a
major fire that destroyed its flagship warehouse, and a protracted legal dispute
over shipping rights. Today the Northwind name survives only as a brand of
preserved goods, the trading empire long since dissolved, but its archives remain
a valuable record of nineteenth-century commerce. Historians frequently cite the
detailed ledgers as a rare window into the logistics of the era.''',
        question="In what year was the Northwind Trading Company founded?",
        expected="1847",
        scoring="numeric",
    ),
    EvalCase(
        id="doc_02_person_role",
        category="long_doc",
        content='''The expedition was a sprawling affair involving dozens of specialists, but three
figures stood at its center. The geologist, Dr. Marisol Vega, was responsible for
mapping the mineral deposits along the ridge.    The expedition's physician, Dr.
Aaron Kepler, managed the team's health through the brutal winter months. And the
logistics, from supply caches to the timing of each push toward the summit, fell
entirely to the quartermaster, Tomas Riedel, whose meticulous planning was later
credited with the expedition's survival when an early storm cut them off from base
camp for eleven days. Without Riedel's stockpiled rations, the account makes clear,
the team would not have lasted the week.''',
        question="Who served as the quartermaster of the expedition?",
        expected="Tomas Riedel",
        scoring="contains",
    ),
    EvalCase(
        id="doc_03_measurement",
        category="long_doc",
        content='''The new suspension bridge represents a significant engineering achievement for
the region. Its main span stretches 1,280 meters between the two principal towers,
making it the longest of its kind in the country.    The towers themselves rise
210 meters above the waterline. Construction required roughly 58,000 tonnes of
steel and took just under six years to complete, finishing two months ahead of the
revised schedule. The design accommodates six lanes of traffic plus a dedicated
pedestrian and cycling path along the eastern edge. Engineers note that the deck
was designed to flex measurably in high winds, a deliberate feature rather than a
flaw, allowing the structure to dissipate stress that would otherwise crack a
rigid span.''',
        question="How many meters long is the main span of the bridge?",
        expected="1280",
        scoring="numeric",
    ),
    EvalCase(
        id="doc_04_cause",
        category="long_doc",
        content='''Investigators eventually traced the outage to a single misconfigured router in
the Frankfurt data center. The device had been updated during a routine maintenance
window, but an engineer transposed two digits in a subnet mask, which silently
black-holed traffic to roughly a third of the European customer base.    For nearly
four hours, requests from those regions simply vanished without an error, making the
fault unusually hard to diagnose. Monitoring dashboards showed healthy upstream
services, which sent the on-call team chasing phantom application bugs before someone
finally inspected the routing tables. The post-mortem recommended automated
validation of network configuration changes before they take effect, a control the
team had previously deferred as low priority.''',
        question="What was the root cause of the outage?",
        expected="misconfigured router",
        scoring="contains",
    ),

    # ------------------------------------------------------------------
    # LAZY_REF (3) — content large enough to be ref-ified (>100 tokens).
    # The runner verifies the store/retrieve roundtrip preserves content,
    # then sends the RETRIEVED content to the LLM (simulating the LLM
    # calling retrieve_context). The answer must come from the content.
    # ------------------------------------------------------------------
    EvalCase(
        id="ref_01_config_value",
        category="lazy_ref",
        content='''# deployment.yaml — production cluster configuration
# Owned by the platform team. Changes require review from two approvers.
# See the runbook for rollback procedures and the on-call escalation policy.
apiVersion: apps/v1
kind: Deployment
metadata:
  name: orders-api
  namespace: production
spec:
  replicas: 6
  selector:
    matchLabels:
      app: orders-api
  template:
    metadata:
      labels:
        app: orders-api
    spec:
      containers:
        - name: orders-api
          image: registry.internal/orders-api:2.14.0
          ports:
            - containerPort: 8080
          resources:
            requests:
              cpu: "500m"
              memory: "512Mi"
            limits:
              cpu: "1000m"
              memory: "1Gi"
          env:
            - name: LOG_LEVEL
              value: "info"
            - name: MAX_WORKERS
              value: "16"
''',
        question="How many replicas are configured for the orders-api deployment?",
        expected="6",
        scoring="numeric",
    ),
    EvalCase(
        id="ref_02_function_in_module",
        category="lazy_ref",
        content='''"""utils/text.py — shared text-processing helpers.

This module is imported by the ingestion pipeline and the search indexer.
Keep it dependency-free so it can run in the lightweight worker sandbox.
"""
import re
import unicodedata


def slugify(value):
    value = unicodedata.normalize("NFKD", value)
    value = value.encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^\\w\\s-]", "", value).strip().lower()
    return re.sub(r"[-\\s]+", "-", value)


def truncate(text, max_chars=280):
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "\\u2026"


def word_count(text):
    return len(text.split())


def normalize_whitespace(text):
    return re.sub(r"\\s+", " ", text).strip()
''',
        question="What is the default value of the max_chars parameter in the truncate function?",
        expected="280",
        scoring="numeric",
    ),
    EvalCase(
        id="ref_03_log_error_detail",
        category="lazy_ref",
        content='''2026-06-20 14:00:00 INFO  ingestion run started batch=q2-final
2026-06-20 14:00:01 INFO  loaded 12000 records from source feed
2026-06-20 14:00:02 INFO  validating schema version 4
2026-06-20 14:00:03 INFO  validating schema version 4
2026-06-20 14:00:03 INFO  validating schema version 4
2026-06-20 14:00:04 INFO  writing to staging table stg_orders
2026-06-20 14:00:05 INFO  writing to staging table stg_orders
2026-06-20 14:00:06 INFO  writing to staging table stg_orders
2026-06-20 14:00:07 INFO  writing to staging table stg_orders
2026-06-20 14:00:09 ERROR constraint violation: duplicate key value violates unique constraint "stg_orders_pkey" detail=(order_id)=(99172) already exists
2026-06-20 14:00:10 INFO  rolling back batch q2-final
2026-06-20 14:00:11 INFO  ingestion run aborted''',
        question="Which order_id caused the duplicate key constraint violation?",
        expected="99172",
        scoring="numeric",
    ),
]
