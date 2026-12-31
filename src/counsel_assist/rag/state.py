from __future__ import annotations

from counsel_assist.models import ConversationState, ConversationTurn
from counsel_assist.rag.routing import MultiLabelQueryRouter
from counsel_assist.rag.service_progress import contact_start
from counsel_assist.rag.telco_context import TelcoContext, current_topic, update_context, update_work
from counsel_assist.rag.telco_goal import resolve_goal
from counsel_assist.rag.telco_focus import (
    BRIEF_REQUEST, asks_about_access, has_incident_subject, needs_subject, prioritizes_topic,
    requests_contact_change, requests_other_provider,
    topic_evidence_clauses,
)
from counsel_assist.rag.telco_reading import TelcoTurnReading


_DEFAULT_CUSTOMER_GOAL = {"billing": "account", "cancel": "lookup", "outage": "next"}


def state_for_reading(state: ConversationState, text: str) -> tuple[ConversationState, str]:
    """Keep old account data out of the model prompt as well as the next reply."""
    start = contact_start(text) if state.tenant_id == "demo-telco" else None
    if start is None:
        return state, text
    return ConversationState(session_id=state.session_id, tenant_id=state.tenant_id), text[start:]


def _format_only(text: str, previous: TelcoContext) -> bool:
    return bool(
        previous.request_goal and not previous.work.closed and BRIEF_REQUEST.search(text)
        and not (requests_other_provider(text) or requests_contact_change(text))
        and not (asks_about_access(text) or prioritizes_topic(text, previous.topic))
        and "?" not in text and "？" not in text
        and not any(topic != "unknown" for topic, _ in topic_evidence_clauses(text))
    )


def _support_reading(
    text: str,
    stated_topic: str,
    reading: TelcoTurnReading | None,
    previous: TelcoContext,
) -> TelcoTurnReading | None:
    if requests_other_provider(text) or requests_contact_change(text):
        return TelcoTurnReading(topic="unknown", goal="clarify")
    if previous.topic == "unknown" and needs_subject(text, stated_topic):
        return TelcoTurnReading(topic="unknown", goal="clarify")
    if reading is None:
        return reading
    mentioned = {topic for topic, _ in topic_evidence_clauses(text)}
    # Status is meaningful only in the workflow that received the request.
    # Do not start an unrelated incident for an elliptical application query.
    if (
        previous.topic == "cancel" and not previous.work.closed
        and stated_topic == "unknown" and reading.topic == "outage" and reading.goal == "status"
        and "outage" not in mentioned and not has_incident_subject(text)
    ):
        return TelcoTurnReading(topic="cancel", goal="proceed")
    if stated_topic == "billing" and asks_about_access(text):
        return TelcoTurnReading(topic="billing", goal="access")
    if reading.topic == "unknown" and stated_topic in _DEFAULT_CUSTOMER_GOAL:
        return TelcoTurnReading(topic=stated_topic, goal=_DEFAULT_CUSTOMER_GOAL[stated_topic])
    if (
        reading.topic == "outage" and stated_topic == previous.topic == "unknown"
        and not reading.reports and not has_incident_subject(text)
    ):
        # Without a symptom or a previous incident, proposing a device change
        # based on an ambiguous pronoun can affect the wrong product.
        return TelcoTurnReading(topic="unknown", goal="clarify")
    if reading.topic in {stated_topic, "unknown"}:
        return reading
    if reading.goal == "access" and previous.topic == "cancel" and "billing" not in mentioned:
        return TelcoTurnReading(topic="cancel", goal="lookup")
    if (
        stated_topic in _DEFAULT_CUSTOMER_GOAL
        and (
            (stated_topic in mentioned and reading.topic not in mentioned)
            or prioritizes_topic(text, stated_topic)
            or (stated_topic in mentioned and previous.topic == reading.topic and len(mentioned) > 1)
            or (previous.topic == stated_topic and reading.topic not in mentioned)
        )
    ):
        # Keep explicit requests as anchors while allowing semantic routing of
        # short followups and selection among multiple topics present in a turn.
        return TelcoTurnReading(
            topic=stated_topic, goal=_DEFAULT_CUSTOMER_GOAL[stated_topic]
        )
    return reading


class ConversationStateBuilder:
    def __init__(self, entity_dictionary: dict[str, list[str]] | None = None) -> None:
        self.entity_dictionary = entity_dictionary or {}
        self.query_router = MultiLabelQueryRouter()

    def append(
        self,
        state: ConversationState,
        turn: ConversationTurn,
        *,
        reading: TelcoTurnReading | None = None,
    ) -> ConversationState:
        active, current = state_for_reading(state, turn.text)
        if active is not state:
            turn = turn.model_copy(update={"text": current})
        if turn.final and active is not state:
            previous = state.telco_context
            state.telco_context = TelcoContext()
            state.telco_context.work.previous_identity_reported = bool(
                previous and previous.work.done("identity")
            )
            state.turns.clear()
            state.entities.clear()
            state.entity_matches.clear()
            state.customer_conditions.clear()
            state.intent = "unknown"
            state.intent_candidates.clear()
            state.telco_reading = None
        state.turns.append(turn)
        if len(state.turns) > 20:
            state.turns = state.turns[-20:]
        if turn.channel != "customer":
            if turn.final and state.tenant_id == "demo-telco":
                context = state.telco_context or TelcoContext()
                update_work(context, turn.text, context.topic, "agent")
                state.telco_context = context
            return state
        is_kshopping = "kshopping" in state.tenant_id.lower()
        if is_kshopping:
            customer_text = state.query.lower()
            routed = self.query_router.route(customer_text, kshopping=True)
            state.intent = routed.primary_intent
            state.intent_candidates = routed.intent_candidates
            found = set(state.entities)
        else:
            previous = state.telco_context or TelcoContext()
            stated_topic = current_topic(turn.text, previous)
            reformat = turn.final and stated_topic == previous.topic and _format_only(turn.text, previous)
            state.telco_reading = (
                _support_reading(turn.text, stated_topic, reading, previous)
                if turn.final
                else None
            )
            if reformat and previous.request_goal:
                # Carry only the purpose, never an operation report or permission.
                state.telco_reading = TelcoTurnReading(topic=previous.topic, goal=previous.request_goal)
            topic = state.telco_reading.topic if state.telco_reading else stated_topic
            state.telco_context = (
                update_context(previous, turn.text, topic, state.telco_reading)
                if turn.final
                else previous
            )
            if turn.final and not reformat:
                proposed = state.telco_reading.goal if state.telco_reading else None
                goal = resolve_goal(state.telco_context, turn.text, proposed) if topic != "unknown" else None
                state.telco_context.request_goal = goal
                state.telco_context.request_text = turn.text[-480:] if goal else ""
                if goal and state.telco_reading is not None and goal != proposed:
                    state.telco_reading = state.telco_reading.model_copy(update={"goal": goal})
            state.intent = topic
            state.intent_candidates = {topic: 1.0} if topic != "unknown" else {}
            customer_text = (
                f"{turn.text.lower()} {state.telco_context.scope.get(topic, '')}"
            )
            found = set()
        for canonical, aliases in self.entity_dictionary.items():
            if any(alias.lower() in customer_text for alias in [canonical, *aliases]):
                found.add(canonical)
        state.entities = sorted(found)
        return state
