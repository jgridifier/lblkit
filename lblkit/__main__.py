"""`python -m lblkit ...` runs the same command line as `lblkit ...` (agents often try this first)."""
import sys

from .cli import main

sys.exit(main())
