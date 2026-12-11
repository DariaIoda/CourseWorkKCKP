"""Desktop entry point and headless calculation interface."""
from pathlib import Path
import argparse
import json
import sys
import traceback
import numpy as np
import panel_fem as base
from quadratic_fem import solve as solve_quadratic


def main():
    if len(sys.argv)==1:
        from gui import Application
        Application().mainloop()
        return
    parser=argparse.ArgumentParser()
    parser.add_argument("--solve",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--order",type=int,choices=(1,2),default=2)
    parser.add_argument("--ansys-model",type=Path)
    parser.add_argument("--import-ansys",type=Path)
    args=parser.parse_args()
    if args.import_ansys:
        folder=args.import_ansys
        p=base.load_parameters(folder/"parameters.json")
        nodes=np.loadtxt(folder/"nodes.txt")
        base.write_csv(folder/"ansys_all_nodes.csv",base.EXTERNAL_COLUMNS,
            [[p.case_id,int(row[0]),*row[1:]] for row in nodes])
        return
    if not args.solve or not args.out:
        parser.error("--solve and --out are required.")
    p=base.load_parameters(args.solve)
    r=(solve_quadratic if args.order==2 else base.solve)(p)
    base.export_result(r,args.out)
    if args.ansys_model:
        from ansys_bridge import export_model
        export_model(r,args.ansys_model)


if __name__=="__main__":
    try:
        main()
    except Exception:
        # Windowed executable also records errors during command-line use.
        Path.cwd().joinpath("panel_error.log").write_text(traceback.format_exc(),encoding="utf8")
        raise
