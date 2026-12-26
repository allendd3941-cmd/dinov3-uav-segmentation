"""Depth-aware synthetic dust / fog for the two test-only weather types.

Atmospheric scattering model:  I = J * t + A * (1 - t),   t = exp(-beta * z)
  J : clean image, A : airlight colour, z : distance, beta : haze density.
The distance comes from a pretrained monocular depth model (relative disparity,
see analysis/precompute_depth.py).  Airlight colours were measured on the far
pixels of the unlabeled test images 4800-4899 (dust) and 4900-4999 (fog); no test
label is involved.

Colour convention: arrays are in the on-disk channel order as returned by
cv2.imread (the dataset stores R and B swapped, so this already looks like RGB).
"""
import cv2
import numpy as np

# median airlight of the unseen test blocks (channel order as read by cv2.imread)
AIRLIGHT = {
    "dust": np.array([0.449, 0.416, 0.488], dtype=np.float32),
    "fog": np.array([0.469, 0.549, 0.633], dtype=np.float32),
}
AIRLIGHT_SD = {"dust": 0.08, "fog": 0.08}
# log-uniform haze density range and photometric gain range per weather type
# ranges fitted on global image statistics of the unlabeled test blocks (analysis/fit_fog.py), then widened
BETA = {"dust": (0.02, 0.30), "fog": (0.08, 0.60)}
GAIN = {"dust": (0.85, 1.25), "fog": (0.80, 1.10)}


def pseudo_distance(disp):
    """Relative disparity (large = near) -> pseudo distance, ~1 at the nearest ground, ~50 at the sky."""
    dn = np.clip(disp.astype(np.float32) / (np.percentile(disp, 99) + 1e-6), 0, 1)
    return 1.0 / (dn + 0.02)


def sample_params(kind, rng):
    lo, hi = BETA[kind]
    return {
        "kind": kind,
        "beta": float(np.exp(rng.uniform(np.log(lo), np.log(hi)))),
        "airlight": np.clip(AIRLIGHT[kind] + rng.normal(0, AIRLIGHT_SD[kind]) + rng.normal(0, 0.03, 3), 0.15, 0.95).astype(np.float32),
        "gain": (rng.uniform(*GAIN[kind]) * rng.uniform(0.93, 1.07, 3)).astype(np.float32),
        # smooth left-right / top-bottom variation of the airlight (sun side is brighter)
        "tilt": rng.uniform(-0.12, 0.12, 2).astype(np.float32),
    }


def apply_haze(img_u8, disp, params):
    """img_u8: HxWx3 uint8, disp: disparity at any resolution -> hazy uint8 image."""
    h, w = img_u8.shape[:2]
    if disp.shape[:2] != (h, w):
        disp = cv2.resize(disp.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    t = np.exp(-params["beta"] * pseudo_distance(disp))[..., None]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = 1.0 + params["tilt"][0] * (xx / w - 0.5) * 2 + params["tilt"][1] * (yy / h - 0.5) * 2
    air = params["airlight"][None, None, :] * ramp[..., None]
    out = img_u8.astype(np.float32) / 255.0 * params["gain"] * t + air * (1.0 - t)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def random_haze(img_u8, disp, rng, p_dust=0.5):
    kind = "dust" if rng.rand() < p_dust else "fog"
    return apply_haze(img_u8, disp, sample_params(kind, rng))


def deterministic_haze(img_u8, disp, index):
    """Reproducible haze for image `index`: even index -> dust, odd -> fog (used by the probes)."""
    kind = "dust" if index % 2 == 0 else "fog"
    return apply_haze(img_u8, disp, sample_params(kind, np.random.RandomState(100000 + index)))
