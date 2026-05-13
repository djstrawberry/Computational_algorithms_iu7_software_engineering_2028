PINK = "\033[95m"
RESET = "\033[0m"


def pink(text: str) -> str:
    return f"{PINK}{text}{RESET}"