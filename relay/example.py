"""A five-request demonstration with invented scores. Try python -m relay.example."""

import argparse

import numpy as np

from .controller import Relay


def run(switch=False):
    """One mock specialist returns scores. No profile weights enter the controller."""
    inputs = np.array(
        [[0.2, 0.0, -1.2], [0.5, -0.1, -2.5], [-2.0, -1.6, 1.3], [0.6, 0.4, -1.1], [0.1, 0.0, -2.1]]
    )
    direction = np.array([-1.0, 1.0, 0.0])
    systems = {
        "live": Relay(1, 3, cap=None),
        "one call": Relay(1, 3),
        "ask again": Relay(1, 3, cap=4, mode="disagree"),
    }
    print("Shared prediction   live   one call   ask again   (a star marks a specialist request)")
    for i, z in enumerate(inputs):

        def callback(rows):
            sign = -1 if switch and i else 1
            return (z + sign * direction)[None, :][rows]

        result = [f"{'ABC'[z.argmax()]:>17}"]
        for name, agent in systems.items():
            probs = agent.predict(z[None, :], callback)
            mark = "*" if agent.called[0] else " "
            result.append(f"{'ABC'[probs.argmax()] + mark:>{len(name) + 3}}")
            agent.observe([-1])  # no label was revealed
        print("".join(result))
    print("Total requests", ", ".join(f"{key} {int(c.calls[0])}" for key, c in systems.items()))
    print("This is a toy example with no true labels. A matching prediction can still be wrong.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--switch", action="store_true", help="Reverse advice after the first request"
    )
    run(parser.parse_args().switch)
