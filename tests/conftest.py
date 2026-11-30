import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# The Marble Music add-on next door, if present, for the compatibility test.
MARBLE = os.path.join(os.path.dirname(ROOT), "blender-marble-music")
if os.path.isdir(MARBLE):
    sys.path.append(MARBLE)
