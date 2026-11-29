import json


def load_json(path):
    """Read a UTF-8 JSON file."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)
