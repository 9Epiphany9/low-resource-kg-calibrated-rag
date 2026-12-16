# -*- coding: utf-8 -*-
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from experiments.run_all import run_all_experiments

if __name__ == "__main__":
    run_all_experiments()
