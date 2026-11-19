"""Launch the local coaching demo from the collection workspace."""
from pathlib import Path
import sys


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    worktree = root/'.worktrees/real-finetune'
    if (worktree/'capstone_imu/demo/app.py').is_file():
        sys.path.insert(0,str(worktree))
    from capstone_imu.demo.app import main
    main()
