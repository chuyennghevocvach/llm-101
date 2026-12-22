"""Check the reported totals or score your own replies to the 30 text requests."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Never, TypedDict

HERE = Path(__file__).resolve().parent
SWITCHES = ("kitchen_light", "garage_light", "bedroom_fan")


class Reply(TypedDict):
    intent: str
    arguments: dict[str, str | int]


def valid(reply: object) -> bool:
    """Check the allowed fields and device capabilities before grading meaning."""
    if not isinstance(reply, dict) or reply.keys() != {"intent", "arguments"}:
        return False
    intent, args = reply["intent"], reply["arguments"]
    if not isinstance(args, dict):
        return False
    if intent in ("clarify", "unsupported"):
        return args == {}
    if intent == "get_temperature":
        return args == {"device_id": "room_sensor"}

    device = args.get("device_id")
    if intent in ("turn_on_device", "turn_off_device", "get_device_status"):
        return args.keys() == {"device_id"} and device in SWITCHES
    if intent == "set_device_value":
        # Python counts False as zero. A fan speed of 0 is legal, False isn't.
        speed = args.get("value")
        return (
            args.keys() == {"device_id", "value"}
            and device == "bedroom_fan"
            and type(speed) is int
            and 0 <= speed <= 100
        )
    if intent == "schedule_device_action":
        delay = args.get("delay_seconds")
        return (
            args.keys() == {"device_id", "action", "delay_seconds"}
            and device in SWITCHES
            and args["action"] in ("on", "off")
            and type(delay) is int
            and 1 <= delay <= 86400
        )
    return False


def unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate request IDs or fields instead of silently keeping the last."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key. Use each ID and field once.")
    return result


def reject_constant(value: str) -> Never:
    """The Python decoder also accepts NaN and Infinity, which JSON forbids."""
    raise ValueError(f"Invalid JSON number: {value}")


def score(key: dict[str, Reply], replies: dict[str, object]) -> Counter[str]:
    """Count each request once, even when its reply fails validation."""
    if not isinstance(replies, dict) or replies.keys() != key.keys():
        raise ValueError("Supply exactly the IDs in requests.json. Use null for a failed reply.")

    hits: Counter[str] = Counter()
    for name, expected in key.items():
        reply = replies[name]
        if not isinstance(reply, dict) or not valid(reply):
            continue
        hits["valid"] += 1
        intent = expected["intent"]
        correct = reply["intent"] == intent
        hits["intent"] += correct
        hits["exact"] += reply == expected

        # The answer key decides the group. Saying "unsupported" for a real
        # device request still counts as a miss in the supported group.
        if intent in ("clarify", "unsupported"):
            hits[intent] += correct
        else:
            hits["supported_intent"] += correct
            # A reply can name the right device but turn it on instead of off.
            hits["supported_arguments"] += reply["arguments"] == expected["arguments"]
            hits["supported_exact"] += reply == expected
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="?", type=Path, help="JSON object keyed by request ID")
    options = parser.parse_args()
    rows = json.loads((HERE / "requests.json").read_text(encoding="utf-8"))
    key: dict[str, Reply] = {row["id"]: row["expected"] for row in rows}
    if len(key) != len(rows) or not all(valid(reply) for reply in key.values()):
        parser.error("Check the request IDs and expected replies in requests.json.")

    groups = Counter(reply["intent"] for reply in key.values())
    total = len(key)
    supported = total - groups["clarify"] - groups["unsupported"]
    if options.predictions is None:
        report = json.loads((HERE / "reported.json").read_text(encoding="utf-8"))
        print(report["source"])
        print(report["evidence"])
        if report["requests"] != total:
            parser.error("The answer key and report have different request counts.")
        hits = Counter(report["counts"])
        # A valid "clarify" or "unsupported" reply always has empty arguments.
        # Every hit in those groups is exact. Subtract them to get 15 - 0 - 10.
        other_hits = hits["clarify"] + hits["unsupported"]
        if hits["supported_intent"] + other_hits != hits["intent"]:
            parser.error("The three groups do not add up to the reported intent count.")
        hits["supported_exact"] = hits["exact"] - other_hits
        limit = min(hits["supported_arguments"], hits["supported_intent"])
        if not 0 <= hits["supported_exact"] <= limit:
            parser.error("Supported exact matches must have both the right intent and arguments.")
    else:
        try:
            text = options.predictions.read_text(encoding="utf-8")
            replies = json.loads(
                text, object_pairs_hook=unique_keys, parse_constant=reject_constant
            )
            hits = score(key, replies)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print("Scored the supplied replies.")

    print(f"Valid replies: {hits['valid']}/{total}")
    print(f"Correct intent: {hits['intent']}/{total}")
    print(f"Exact match: {hits['exact']}/{total}")
    print(f"Supported intent: {hits['supported_intent']}/{supported}")
    print(f"Supported arguments: {hits['supported_arguments']}/{supported}")
    print(f"Supported exact match: {hits['supported_exact']}/{supported}")
    print(f"Clarification: {hits['clarify']}/{groups['clarify']}")
    print(f"Unsupported: {hits['unsupported']}/{groups['unsupported']}")


if __name__ == "__main__":
    main()
