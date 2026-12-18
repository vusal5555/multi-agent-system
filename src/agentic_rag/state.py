from typing import TypedDict


class State(TypedDict):
    question: str
    tasks: list[str]
