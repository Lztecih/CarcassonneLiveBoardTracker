"""Read and write JSON files, closing the file afterwards."""
import json


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def save_json(obj, path, **kw) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, **kw)
