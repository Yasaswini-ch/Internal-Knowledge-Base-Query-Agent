from __future__ import annotations

import uuid
from typing import Any, Dict

from project.agents.planner import PlannerAgent
from project.agents.worker import WorkerAgent
from project.agents.evaluator import EvaluatorAgent
from project.core.a2a_protocol import create_user_message
from project.core.observability import log_request_start, log_error
from project.memory.session_memory import get_session_memory


class MainAgent:
    """
    High-level orchestrator that wires Planner, Worker, and Evaluator together
    into a single user-facing agent.
    """

    def __init__(self) -> None:
        self.planner = PlannerAgent()
        self.worker = WorkerAgent()
        self.evaluator = EvaluatorAgent()
        self.session_memory = get_session_memory()

    def handle_message(self, user_input: str) -> Dict[str, Any]:
        session_id = "session_" + uuid.uuid4().hex
        trace_id = "trace_" + uuid.uuid4().hex

        try:
            # Initialize session
            self.session_memory.create_session(session_id=session_id, user_info={})
            user_message = create_user_message(session_id=session_id, text=user_input)
            user_message.trace_id = trace_id

            # Log and store user turn
            log_request_start(
                session_id=session_id, user_text=user_input, trace_id=trace_id
            )
            self.session_memory.append_turn(
                session_id=session_id,
                role="user",
                content={"text": user_input},
            )

            # Planner: create plan
            plan = self.planner.create_plan(user_message=user_message)
            self.session_memory.append_turn(
                session_id=session_id,
                role="planner",
                content={"plan_id": plan.plan_id},
            )

            # Worker: execute plan
            work_results = self.worker.run_plan(plan=plan, trace_id=trace_id)
            self.session_memory.append_turn(
                session_id=session_id,
                role="worker",
                content={"steps_completed": [wr.step_id for wr in work_results]},
            )

            # Evaluator: evaluate and finalize answer
            final_answer = self.evaluator.evaluate(
                user_message=user_message, work_results=work_results
            )
            self.session_memory.append_turn(
                session_id=session_id,
                role="evaluator",
                content={"answer_text": final_answer.answer_text},
            )

            response = {
                "response": final_answer.answer_text,
                "session_id": session_id,
                "trace_id": trace_id,
                "confidence": final_answer.confidence,
                "citations": final_answer.citations,
            }
            return response
        except Exception as exc:  # noqa: BLE001
            log_error("Error handling message", exc, trace_id=trace_id)
            return {
                "response": "An error occurred while handling your request.",
                "session_id": session_id,
                "trace_id": trace_id,
                "error": str(exc),
            }


def run_agent(user_input: str):
    agent = MainAgent()
    result = agent.handle_message(user_input)
    return result["response"]

