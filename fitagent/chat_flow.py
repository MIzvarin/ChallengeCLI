"""Dispatch chat turns and keep documentation help separate from actions."""

import json

from fitagent.assistant_tools import run_tools
from fitagent.domain import profile_for_model
from fitagent.goal_state import PLANNING
from fitagent.goal_workflow import ACCEPT_PLAN
from fitagent.nutrition import MILK_REQUEST
from fitagent.storage import CHAT_SESSION_ERROR
from fitagent.training import ACCEPT as ACCEPT_TRAINING
from fitagent.training import PROFILE_ERROR as TRAINING_PROFILE_ERROR


def _is_planning_reply(service, text):
    """Recognize the exact reply suggested by the planning stage."""
    if text.casefold() != "продолжить":
        return False
    state = service.workflow.state()
    return state is not None and state["stage"] == PLANNING


def route_tools(service, question, memory, history, *, manage_goal, explicit_plan, routing=None):
    """Return whether to resume planning and any answer from assistant tools."""
    planning_reply = manage_goal and _is_planning_reply(service, question)
    if explicit_plan or planning_reply:
        # Neither a menu request nor a planning prompt can close a task or goal.
        memory["completion"] = "none"
    elif service.assistant_tools and manage_goal:
        return False, run_tools(
            service, question, memory, history, plan=routing["tools"] if routing else None
        )
    return planning_reply, None


def pending_milk_route(service, message_id, question, explicit_plan):
    """Resolve a menu reply before general tools can interpret it as a profile edit."""
    if explicit_plan or not service.nutrition:
        return None, None
    pending = service.memory.repository.pending_menu(message_id)
    route = None
    if pending and MILK_REQUEST.search(pending["request"]):
        route = service.nutrition.plan_route({"question": question}, pending)
        if not route:
            pending = None
    return pending, route


def route_nutrition(
    service,
    question,
    history,
    profile,
    goal,
    memory,
    *,
    explicit_plan=False,
    planning_reply=False,
    pending=None,
    route=None,
    routing=None,
):
    if routing and not routing["menu"] and not (explicit_plan or pending or route):
        return None
    if planning_reply and not pending:
        return None
    topic = memory["dialogue"]
    payload = {
        "question": question,
        "dialogue": history,
        "profile": profile_for_model(profile),
        "goal": goal,
        "goal_state": service.workflow.state(goal) if goal else None,
        "facts": json.loads(
            service.memory.context(
                memory, topic_id=topic["topic_id"], related_topic_ids=topic["related_topic_ids"]
            )
        ),
    }
    if not route and (explicit_plan or pending):
        route = service.nutrition.plan_route(payload, pending)
    if planning_reply and not route:
        return None
    if pending and route:
        memory["completion"] = "none"
        payload["menu_request"] = pending["request"]
        if route["action"] == "clarify" and MILK_REQUEST.search(
            pending["request"] + " " + question
        ):
            payload["menu_request"] += "\n" + question
    else:
        route = route or service.nutrition.route(payload)
        if route["action"] == "clarify" and MILK_REQUEST.search(question):
            payload["menu_request"] = question
            memory["completion"] = "none"
    payload["nutrition_request"] = route
    return payload


def chat_turn(service, text):
    original = text.strip()
    if not original:
        raise ValueError("Введите ответ или вопрос.")
    session = service.store.session_id()
    text, help_prefix = original, ""
    routing = None
    guide = service.documentation_help
    if (
        guide is not None
        and not service.onboarding.accepts_standalone_answer(original)
        and not _is_planning_reply(service, original)
    ):
        if (
            service.assistant_tools
            and service.nutrition
            and service.current_profile()
            and service.onboarding.state() is None
        ):
            routing = {}
        text, help_prefix = guide.prepare_turn(original, session, service.clock, routing=routing)
        if not text:
            return help_prefix, None
    return _dispatch(service, text, original, help_prefix, session, routing)


def _dispatch(service, text, original, help_prefix, session, routing):
    store = service.store
    command = text.casefold()
    if not service.current_profile() or service.onboarding.state() is not None:
        if command in {"/training", ACCEPT_TRAINING} or command.startswith("/training "):
            raise ValueError(TRAINING_PROFILE_ERROR)
        return _onboarding_reply(service, text, original, help_prefix, session), None
    if text.startswith(("/confirm", "/cancel")):
        response = service.actions.command(text)
        store.message("user", text, service.clock(), "control")
        store.message("assistant", response, service.clock(), "control")
        return response, None
    if command == ACCEPT_PLAN:
        return service.workflow.confirm(text), None
    try:
        response = service.training_chat.respond(text)
    except ValueError as exc:
        if not help_prefix or str(exc) == CHAT_SESSION_ERROR:
            raise
        response = help_prefix + str(exc)
        if not store.save_exchange(session, original, response, service.clock(), "help"):
            raise ValueError(CHAT_SESSION_ERROR) from None
        return response, None
    if response is None:
        return service._answer(
            text,
            manage_goal=True,
            source_text=original,
            help_prefix=help_prefix,
            session=session,
            routing=routing,
        )
    response = help_prefix + response
    if not store.save_training_exchange(session, original, response, service.clock()):
        service.training_chat.reset()
        raise ValueError(CHAT_SESSION_ERROR)
    return response, None


def _onboarding_reply(service, text, original, help_prefix, session):
    store = service.store
    source_id = None
    if help_prefix:
        source_id = store.message("user", original, service.clock(), "onboarding", session=session)
    try:
        response = service.onboarding.respond(text, session=session, source_id=source_id)
    except ValueError as exc:
        if not help_prefix or str(exc) == CHAT_SESSION_ERROR:
            raise
        response = str(exc)
    response = help_prefix + response
    store.message("assistant", response, service.clock(), "onboarding", session=session)
    return response
