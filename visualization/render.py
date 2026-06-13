import sys
import os

# ANSI Colors
RESET = "\033[0m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
CYAN = "\033[36m"
GRAY = "\033[90m"

def render_console(env):
    """
    Prints a color-coded grid representing the environment to the terminal.
    """
    print("\n" + "="*30)
    print(f"Step: {env.steps} | Item: {'[YES]' if env.has_item else '[NO]'}")
    
    for r in range(env.grid_size):
        row_str = ""
        for c in range(env.grid_size):
            if r == env.r and c == env.c:
                row_str += f"{YELLOW}R {RESET}"
            elif (r, c) in env.shelves:
                row_str += f"{GRAY}# {RESET}"
            elif (r, c) == env.pickup_zones[env.pickup_id]:
                row_str += f"{CYAN}P {RESET}"
            elif (r, c) == env.dropoff_zones[env.dropoff_id]:
                row_str += f"{RED}D {RESET}"
            else:
                row_str += ". "
        print(row_str)
    print("="*30)
