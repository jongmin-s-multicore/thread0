"""wacwm_env_v2.py: wacwm_env.py (SHA256SUMS_gen_wacwm 3944734c, V passed, imported and changed in place at import) with the look and fill changes of the Engineer's GPU smoke (water_sim.md 25; Coder0 2026-12-09):
  - render(draw_planes=cfg["draw_planes"], default 0): the build draws the floor plane (a dark grid band behind the table) unless draw_planes is 0; the ACWM frames have a plain white background;
  - cfg["rows_scale"] (default 1.0): the particle rows of an amount are multiplied by it (rows = round(a * fill_1x * cup_h / 0.055 * lz * rows_scale)), so that the fill fraction that the original's probe
    reads at 1.0x can be tuned to 0.3999 (water settles denser than the lattice spacing: gen_wacwm_v3 --tune_fill); the amounts stay proportional (V-amount);
  - the light (cfg light_dir, light_fov, set before pyflex.init, already in wacwm_env) and the settle length (cfg settle, read at every reset) are searched by gen_wacwm_v3 --look / --sweep_settle.
Importing this module replaces wacwm_env.rows_of and WaterACWMEnv.render; wacwm_env.n_particles and every caller (gen_wacwm) use the new rows_of through the module's namespace."""
import numpy as np

import wacwm_env as E

E.DEFAULT_CFG.setdefault("rows_scale", 1.0)
E.DEFAULT_CFG["draw_planes"] = 0


def rows_of(cfg, amount):
    """particle rows (lx particles each) of an amount: the water height as a share of the cup height is fill_1x * amount, times rows_scale"""
    return int(round(amount * cfg["fill_1x"] * cfg["cup_h"] / E.R_FLUID * cfg["lz"] * float(cfg.get("rows_scale", 1.0))))


def render(self):
    a = np.asarray(self.p.render(draw_planes=int(self.cfg.get("draw_planes", 0)), render_depth=True)).reshape(E.IMG, E.IMG, 5)
    img = np.clip(np.rint(a[..., :3]), 0, 255).astype(np.uint8)
    if self.cfg["bg"] == "depth":
        img[a[..., 4] > E.BG_DEPTH] = 255
    return img


E.rows_of = rows_of
E.WaterACWMEnv.render = render
