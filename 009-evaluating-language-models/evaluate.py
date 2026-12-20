"""Grade the two invented replies in lesson 009. No model or device is needed."""

import json
from pathlib import Path
from typing import TypedDict


class Reply(TypedDict):
    """A single request as understood by the assistant."""

    intent: str
    arguments: dict[str, str | int]


# Keep the key fixed while editing replies.json.
ANSWER_KEY: dict[str, Reply] = {
    # "Turn off the kitchen light in five minutes." Five minutes = 300 seconds.
    "light": {
        "intent": "schedule_device_action",
        "arguments": {
            "device_id": "kitchen_light",
            "action": "off",
            "delay_seconds": 300,
        },
    },
    # "Turn off the bedroom fan." Here the intent itself tells us to turn it off.
    "fan": {
        "intent": "turn_off_device",
        "arguments": {"device_id": "bedroom_fan"},
    },
}


def valid(reply: object) -> bool:
    """Check the three operations in this exercise without looking at the key."""
    if not isinstance(reply, dict) or reply.keys() != {"intent", "arguments"}:
        return False
    args = reply["arguments"]
    if not isinstance(args, dict):
        return False
    # Both lights are allowed. Only the grader knows which one the user named.
    if args.get("device_id") not in ("kitchen_light", "garage_light", "bedroom_fan"):
        return False
    if reply["intent"] in ("turn_on_device", "turn_off_device"):
        return args.keys() == {"device_id"}
    if reply["intent"] != "schedule_device_action":
        return False
    delay = args.get("delay_seconds")
    # JSON true becomes Python True, which would otherwise count as 1 second.
    return (
        args.keys() == {"device_id", "action", "delay_seconds"}
        and args["action"] in ("on", "off")
        and isinstance(delay, int)
        and not isinstance(delay, bool)
        and 1 <= delay <= 86400
    )


def main() -> None:
    """Keep every expected request in the denominator, even a missing reply."""
    replies = json.loads(Path(__file__).with_name("replies.json").read_text("utf-8"))
    if not isinstance(replies, dict):
        raise ValueError("Expected an object with replies named light and fan.")

    intents = arguments = exact = 0
    for name, expected in ANSWER_KEY.items():
        reply = replies.get(name)
        if not valid(reply):
            print(f"{name}: missing or invalid reply")
            continue

        # The fan can be right in one column and wrong in the other.
        same_intent = reply["intent"] == expected["intent"]
        same_args = reply["arguments"] == expected["arguments"]
        print(f"{name}: intent={same_intent}, arguments={same_args}")
        intents += int(same_intent)
        arguments += int(same_args)
        exact += int(same_intent and same_args)

    total = len(ANSWER_KEY)
    print(f"Intent: {intents}/{total}")
    print(f"Arguments: {arguments}/{total}")
    print(f"Exact: {exact}/{total}")


if __name__ == "__main__":
    main()
