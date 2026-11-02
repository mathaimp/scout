"""Rough training terrain: one heightfield of multi-scale noise.

    terrain = Terrain(TerrainConfig())
    model = terrain.build_model()   # the robot scene with the plane swapped for the terrain
    terrain.ground(x, y)            # exact ground height under (x, y): numpy, or jax with xp=jnp
    terrain.tiles                   # per spawn tile: centre, level, ground height at the centre

The map is built from `block`-sized heightfield geoms "floor_<i>" sharing
their edge vertices (one continuous surface; see TerrainConfig.block).

Two noise layers, both scaled per row (difficulty level d = row / (levels - 1)):
  roughness   uniform 0..rough_amp(d) at every heightfield vertex
  undulation  band-limited noise (wavelengths 1-3 m) scaled so its 95th
              percentile slope is slope_deg(d): natural uphill and downhill
Amplitudes ramp between rows over `blend` and to 0 at the flat border, so
the surface is continuous everywhere. Tile (row r, column c) is a 4 m spawn
area centred at (c * tile, r * tile).

The ground lookup reproduces MuJoCo's heightfield triangulation exactly (each
cell split along the diagonal from (row, col) to (row + 1, col + 1)).
"""

import mujoco
import numpy as np

from scout_rl import constants as C
from scout_rl.sim.config import TerrainConfig


class Terrain:
    def __init__(self, cfg: TerrainConfig = TerrainConfig()):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        T = cfg.tile
        # heightfield grid: x along columns, y along rows (MuJoCo's layout)
        self.x0 = -T / 2 - cfg.border
        self.y0 = -T / 2 - cfg.border
        nx = int(round((cfg.copies * T + 2 * cfg.border) / cfg.res)) + 1
        ny = int(round((cfg.levels * T + 2 * cfg.border) / cfg.res)) + 1
        x = self.x0 + np.arange(nx) * cfg.res
        y = self.y0 + np.arange(ny) * cfg.res

        # per-row amplitude profile along y (0 on the border), x mask for the side borders
        d = np.arange(cfg.levels) / max(cfg.levels - 1, 1)
        knots, ramp = [], []
        for r in range(cfg.levels):
            knots += [r * T - T / 2 + cfg.blend / 2, r * T + T / 2 - cfg.blend / 2]
            ramp += [d[r], d[r]]
        lo_y, hi_y = -T / 2 - cfg.blend / 2, (cfg.levels - 1) * T + T / 2 + cfg.blend / 2
        level_y = np.interp(y, [lo_y] + knots + [hi_y], [np.nan] + ramp + [np.nan])
        inside_y = np.clip(
            np.minimum(y - (-T / 2 - cfg.blend), (cfg.levels - 0.5) * T + cfg.blend - y)
            / cfg.blend,
            0,
            1,
        )
        inside_x = np.clip(
            np.minimum(x - (-T / 2 - cfg.blend), (cfg.copies - 0.5) * T + cfg.blend - x)
            / cfg.blend,
            0,
            1,
        )
        level_y = np.nan_to_num(level_y, nan=0.0)
        mask = inside_y[:, None] * inside_x[None, :]

        def lerp(rng_, dd):
            return rng_[0] + (rng_[1] - rng_[0]) * dd

        rough = rng.uniform(0.0, 1.0, (ny, nx)) * lerp(cfg.rough_amp, level_y)[:, None]
        und = (
            self._undulation(rng, ny, nx)
            * np.tan(np.radians(lerp(cfg.slope_deg, level_y)))[:, None]
        )
        self.x, self.y, self.H = x, y, (rough + und) * mask

        cx, cy = np.meshgrid(np.arange(cfg.copies) * T, np.arange(cfg.levels) * T)
        self.tiles = {
            "centre": np.stack([cx.ravel(), cy.ravel()], -1),
            "level": np.repeat(np.arange(cfg.levels), cfg.copies),
        }
        self.tiles["ground"] = self.ground(self.tiles["centre"][:, 0], self.tiles["centre"][:, 1])

    def _undulation(self, rng, ny, nx):
        """Band-limited noise with a 95th-percentile slope of 1 (tan 45°)."""
        lam_lo, lam_hi = self.cfg.wavelength
        f = np.fft.rfft2(rng.standard_normal((ny, nx)))
        ky = np.fft.fftfreq(ny, self.cfg.res)[:, None]
        kx = np.fft.rfftfreq(nx, self.cfg.res)[None, :]
        k = np.hypot(kx, ky)
        f[(k < 1.0 / lam_hi) | (k > 1.0 / lam_lo)] = 0.0
        u = np.fft.irfft2(f, s=(ny, nx))
        gy, gx = np.gradient(u, self.cfg.res)
        return u / np.percentile(np.hypot(gx, gy), 95)

    # -------------------------------------------------------------- lookup
    def ground(self, px, py, xp=np):
        """Ground height under (px, py), any broadcastable shape (xp = numpy or jax.numpy)."""
        H = xp.asarray(self.H)
        res = self.cfg.res
        fx = xp.clip((px - self.x0) / res, 0.0, H.shape[1] - 1.000001)
        fy = xp.clip((py - self.y0) / res, 0.0, H.shape[0] - 1.000001)
        c, r = xp.floor(fx).astype(int), xp.floor(fy).astype(int)
        uu, vv = fx - c, fy - r
        h00, h10 = H[r, c], H[r, c + 1]  # (row, col): u along x, v along y
        h01, h11 = H[r + 1, c], H[r + 1, c + 1]
        upper = h00 + uu * (h11 - h01) + vv * (h01 - h00)  # triangle (0,0) (0,1) (1,1)
        lower = h00 + uu * (h10 - h00) + vv * (h11 - h10)  # triangle (0,0) (1,1) (1,0)
        return xp.where(vv >= uu, upper, lower)

    # -------------------------------------------------------------- model
    def build_model(self, scene_xml: str = C.SCENE_XML) -> mujoco.MjModel:
        """The scene with its plane floor replaced by this terrain: block
        heightfield geoms "floor_0", "floor_1", ... that keep every contact
        setting of the plane (friction, priority, collision groups, solver
        params). Each block's vertices are a window of H, so the surface and
        its triangulation are exactly those of one big heightfield."""
        spec = mujoco.MjSpec.from_file(scene_xml)
        floor = spec.geom("floor")
        contact = dict(
            friction=np.array(floor.friction),
            priority=floor.priority,
            contype=floor.contype,
            conaffinity=floor.conaffinity,
            solref=np.array(floor.solref),
            solimp=np.array(floor.solimp),
            margin=floor.margin,
        )
        material = floor.material
        spec.delete(floor)

        for i, (r0, r1, c0, c1) in enumerate(self.blocks()):
            H = self.H[r0 : r1 + 1, c0 : c1 + 1]
            lo, hi = float(H.min()), float(H.max())
            elev = max(hi - lo, 1e-3)
            rx, ry = (self.x[c1] - self.x[c0]) / 2, (self.y[r1] - self.y[r0]) / 2
            hf = spec.add_hfield(
                name=f"terrain_{i}", nrow=H.shape[0], ncol=H.shape[1], size=[rx, ry, elev, 0.1]
            )
            hf.userdata = ((H - lo) / elev).ravel().tolist()
            spec.worldbody.add_geom(
                name=f"floor_{i}",
                type=mujoco.mjtGeom.mjGEOM_HFIELD,
                hfieldname=f"terrain_{i}",
                pos=[self.x[c0] + rx, self.y[r0] + ry, lo],
                material=material,
                **contact,
            )
        return spec.compile()

    def blocks(self):
        """(first row, last row, first col, last col) vertex windows of H, one
        per heightfield geom; neighbours share their edge row / column."""
        n = max(int(round(self.cfg.block / self.cfg.res)), 1)  # cells per block
        rows = [(a, min(a + n, self.H.shape[0] - 1)) for a in range(0, self.H.shape[0] - 1, n)]
        cols = [(a, min(a + n, self.H.shape[1] - 1)) for a in range(0, self.H.shape[1] - 1, n)]
        return [(r0, r1, c0, c1) for r0, r1 in rows for c0, c1 in cols]
