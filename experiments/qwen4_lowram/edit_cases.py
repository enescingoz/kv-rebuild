"""Fixed, source-available inputs for code edits plus a free-form control."""

from pathlib import Path

CASES = ("rename", "validation", "docs", "rewrite", "story")
ROOT = Path(__file__).resolve().parent


def prompt(name):
    if name == "rename":
        source = (ROOT / "slots.py").read_text()
        task = "Rename resident to loaded everywhere in this Python file, including attributes and local variables. Keep all other text unchanged."
    elif name == "docs":
        source = (ROOT / "turns.py").read_text()
        task = "Add a one-sentence docstring to every function or method that lacks a docstring. Leave existing docstrings and code unchanged."
    elif name == "validation":
        source = (ROOT / "history.py").read_text().split("def path_for")[0]
        task = "Change the default zlib compression level here from 6 to 3 and make it a keyword-only argument to the tokens function. Preserve all unrelated code."
    elif name == "rewrite":
        source = (ROOT / "slots.py").read_text()
        task = "Simplify this code by moving the eviction decision to a separate helper. Keep the public API unchanged and explain the change in a short comment."
    elif name == "story":
        return "Write a 200-word story about a detective investigating an abandoned railway station."
    else:
        raise ValueError("Unknown workload")
    return (
        task
        + " Output the entire edited file inside a single python code block with no explanation.\n\n```python\n"
        + source
        + "\n```"
    )
