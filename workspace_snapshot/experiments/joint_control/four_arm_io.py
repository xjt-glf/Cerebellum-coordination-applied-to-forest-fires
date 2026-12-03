"""Use the same public-only display and manual plan codec in a separate run."""
import json
import subprocess
import sys
from . import three_action_io as io
from .four_arm import ROOT


def main():
    io.ROOT=ROOT
    original=subprocess.run
    def run(command,**kwargs):
        command=list(command)
        command=[x.replace('joint_control.three_action','joint_control.four_arm') for x in command]
        return original(command,**kwargs)
    # Only redirect this module's existing stdin plan submission; never generate
    # plans or read any private simulator data.
    io.subprocess.run=run
    io.main()


if __name__=='__main__':main()
