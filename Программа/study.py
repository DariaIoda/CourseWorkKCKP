"""Repeat the Python Tet10 research series; output must be a new folder."""
from dataclasses import replace
from pathlib import Path
import argparse,json,time
import numpy as np
from panel_fem import Parameters,export_result,save_parameters,generate_block,write_csv
from quadratic_fem import solve

def study(folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("Требуется пустая папка.")
    p=Parameters()
    fine=replace(p,angular_divisions=40,radial_divisions=6,core_divisions=3)
    cases=[("standard_q",p),("fine_q",fine),
        ("dense_q",replace(p,angular_divisions=64,radial_divisions=9,core_divisions=3)),
        ("without_ring",replace(fine,reinforced=False)),
        ("half_load",replace(p,force_y=-250)),("stiff_core",replace(p,core_E=1e8))]
    rows=[]
    for name,params in cases:
        start=time.time()
        result=solve(params,progress=print)
        export_result(result,folder/name)
        save_parameters(params,folder/(name+".json"))
        rows.append(dict(result.summary,name=name,wall_seconds=time.time()-start))
    h=replace(p,curvature_radius=0,skin_E=3e9,core_E=3e9,ring_E=3e9,
              skin_nu=0,core_nu=0,ring_nu=0,reinforced=False)
    result=solve(h,mesh=generate_block(h))
    exact=h.force_y*result.mesh.points[:,1]/(h.skin_E*h.width*h.thickness)
    exact_s=h.force_y/(h.width*h.thickness)
    benchmark={"exact_top_uy_m":float(exact.min()),"exact_sigma_yy_Pa":exact_s,
        "displacement_relative_error":float(np.max(abs(result.displacement[:,1]-exact))/np.max(abs(exact))),
        "stress_relative_error":float(np.max(abs(result.stress[:,1]-exact_s))/abs(exact_s))}
    export_result(result,folder/"analytical")
    info={"cases":rows,"benchmark":benchmark,"source":"Python Tet10; ANSYS must be run separately."}
    (folder/"research.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")
    keys=["name","nodes","elements","max_displacement_m","max_von_mises_Pa",
          "max_gauss_von_mises_Pa","strain_energy_J","free_residual_relative","force_balance_relative"]
    write_csv(folder/"research.csv",keys,([row[k] for k in keys] for row in rows))
    return info

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    study(parser.parse_args().out)
