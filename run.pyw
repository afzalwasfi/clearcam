"""Starts ClearCam from any folder; also the entry point of the packaged app."""

import sys

from clearcam.__main__ import main

raise SystemExit(main(sys.argv[1:]))
