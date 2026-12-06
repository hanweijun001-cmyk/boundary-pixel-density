"""RAW-domain defect check (PROTOCOL Amendment 10): evaluate_multi_v2 with defects on the Bayer plane.

Claude 2026-11-25. The engine is unchanged; three functions are swapped:
  apply_defects   -> raw_sim.raw_apply (camera chain with sensor-plane defects; also for clean)
  mask_statistics -> computed on the 3x3-dilated supplied mask (H4 selector input)
  repair_image    -> repairs the 3x3-dilated supplied mask
Usage: same arguments as evaluate_multi_v2.py.
"""
import evaluate_multi_v2 as ev
import raw_sim

_stats, _repair = ev.mask_statistics, ev.repair_image

ev.apply_defects = raw_sim.raw_apply
ev.mask_statistics = lambda supplied: _stats(raw_sim.footprint(supplied))
ev.repair_image = lambda image, supplied, handling: _repair(image, raw_sim.footprint(supplied), handling)

if __name__ == '__main__':
    ev.main()
