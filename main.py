#!/usr/bin/env python3
"""SpectraFlow: 3D color cloud visualization for videos and images."""

from multiprocessing import freeze_support
from spectraflow.visualizer import SpectraFlowVisualizer


def main() -> None:
    freeze_support()
    viz = SpectraFlowVisualizer()
    viz.run()


if __name__ == "__main__":
    main()
