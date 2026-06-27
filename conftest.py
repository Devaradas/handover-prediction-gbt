"""Make repo-root modules importable from tests (pytest adds this dir to sys.path)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
