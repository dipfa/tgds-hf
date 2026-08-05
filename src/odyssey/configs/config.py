import os
import argparse

def base_parser():
    """Baseline args."""
    parser = argparse.ArgumentParser()
    parser.add_argument("-root", "--root", dest='root', default='/workspace/data', type=str, help="Name of root dir, e.g. PVC storage.")
    parser.add_argument("-pro", "--project", dest='project', default='ehrformer', type=str, help="Name of project dir")
    parser.add_argument("-datasource", "--datasource", dest='datasource', default='interim', type=str, choices=['interim', 'synthetic'], help="Name of source dataset dir, stored in different location.")
    parser.add_argument("-dataset", "--dataset", dest='dataset', default='cdw', type=str, choices=['cdw', 'synthetic'], help="Name of dataset dir.")
    parser.add_argument("-traj", "--trajectory", type=str, dest="trajectory", default='initial', choices=['initial', 'recent'], help="Name of trajectory.")
    parser.add_argument("-variant", "--variant", type=str, dest="variant", default='variant', help="Name of dataset variant.")
    parser.add_argument("-ml", "--max_length", type=int, dest="max_length", default=512, choices=[128, 256, 512, 1024], help="Max. context window lengths to process.")
    parser.add_argument("-cpus", "--cpus", type=int, dest="cpus", default=32, help="Number of CPUs.")
    
    return parser

def get_data_path(args):
    """Data path where source data is stored. Assumption: shared path with other projects."""
    return os.path.join(
        args.root,
        "data",
        args.datasource
    )

def get_seq_data_path(args):
    """Data path where sequential data is stored."""
    return os.path.join(
        args.root,
        args.project,
        "data",
        args.dataset,
        args.trajectory,
        args.variant
    )

def get_output_path(args):
    """Data path where sequential data is stored."""
    return os.path.join(
        args.root,
        args.project,
        "output",
        args.dataset
    )
