"""The host tests describe the Kebbi Air, whose motors were measured: they run with its profile whatever the window sets (start-kebbi3.cmd sets the Kebbi 3's). The tests of the Kebbi 3's profile pass its name to their own subprocess."""
import os

os.environ["MEDCARE_KEBBI_DEVICE"] = "kebbi-air"
