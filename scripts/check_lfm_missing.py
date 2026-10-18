"""Recover only the explicitly authorized missing-answer continuation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import check_lfm_seven_skip as checker
from scripts.launch_lfm_missing import PREP

if __name__=='__main__':
    checker.PREP=PREP
    checker.main()
