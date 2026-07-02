"""p12_engine_check.py — validate 02b's new _res_full/transport_pair_m: the mother-engine
HH path must reproduce 02_transport.transport_pair (within RNG-tie noise); PROB smaller."""
import importlib.util as ilu
from pathlib import Path

here = Path(__file__).resolve().parent
def load(n, p):
    s = ilu.spec_from_file_location(n, str(here / p)); m = ilu.module_from_spec(s)
    s.loader.exec_module(m); return m
M = load("m02b", "02b_transport_mother.py")
T = M.T

iso, y0, y1, line = "idn", 2000, 2007, 3.00
hh0 = M.hh_anchored(iso, y0, line); hh1 = M.hh_anchored(iso, y1, line)
ref = T.transport_pair(hh0, hh1, line, margin="kids", hold_childless=True)   # household engine
mhh = M.transport_pair_m(iso, y0, y1, line, method="HH")                     # mother engine, HH unit
mpr = M.transport_pair_m(iso, y0, y1, line, method="PROB")                   # mother engine, PROB

keys = ["H_base", "H_cf", "H_base_wk", "H_cf_wk", "H_base_wok", "H_cf_wok",
        "child_base", "child_cf", "child_denom", "child_comp", "d_extensive", "d_intensive"]
print(f"{'key':14}{'ref(HH)':>10}{'mom(HH)':>10}{'mom(PROB)':>11}")
for k in keys:
    print(f"{k:14}{ref.get(k, float('nan')):10.4f}{mhh.get(k, float('nan')):10.4f}"
          f"{mpr.get(k, float('nan')):11.4f}")
print(f"\nall-person fwd margin: ref {ref['H_base']-ref['H_cf']:.4f} | "
      f"momHH {mhh['H_base']-mhh['H_cf']:.4f} | momPROB {mpr['H_base']-mpr['H_cf']:.4f}")
print(f"child effect:          ref {ref['child_base']-ref['child_cf']:.4f} | "
      f"momPROB {mpr['child_base']-mpr['child_cf']:.4f}")
print(f"ext+int=total (PROB):  {mpr['d_extensive']+mpr['d_intensive']:.4f} vs "
      f"{mpr['H_base']-mpr['H_cf']:.4f}")
print(f"childless leakage (PROB H_base_wok-H_cf_wok): {mpr['H_base_wok']-mpr['H_cf_wok']:.6f}")