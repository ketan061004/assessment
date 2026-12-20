"""One live OpenAI call through retrieval and generation; print no credentials.

Run explicitly: python -m scripts.check_llm
Uses the configured model and API key and may incur API charges.
"""

import json

from solution.pipeline import TicketAssistant
from solution.schemas import TicketInput


def main():
    ticket = TicketInput(
        ticket_id="T-90001", created_at="2026-12-20T10:00:00Z", client_id="C-SMOKE",
        subject="Bill cannot post", description="Supplier bill is dated in a closed month. FIN-AP-217 appears when posting.",
    )
    prediction = TicketAssistant().process(ticket)
    print(json.dumps(dict(
        ticket_id=prediction.ticket_id, module=prediction.classification.module,
        visibility=prediction.visibility, citations=[source.id for source in prediction.citations],
        telemetry=prediction.telemetry.model_dump(), debug=prediction.debug,
    ), indent=2))
    if prediction.debug.get("fallback"):
        raise SystemExit(1)
    if "T-10001" not in {source.id for source in prediction.citations}:
        raise SystemExit("Live call completed but did not cite the expected historical source")
    print("PASS: live retrieval, OpenAI structured classification and validated prediction.")


if __name__ == "__main__":
    main()
