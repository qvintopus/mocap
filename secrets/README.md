# secrets/ (gitignored except this file)

Licensed files you download yourself. Never committed, never baked into Docker (mounted read-only).

```
body_models/smplx/SMPLX_NEUTRAL.npz SMPLX_MALE.npz SMPLX_FEMALE.npz     <- smpl-x.is.tue.mpg.de "SMPL-X v1.1 (NPZ+PKL)"
body_models/smpl/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl (+ _m_, _f_) <- smpl.is.tue.mpg.de "SMPL for Python v1.1.0"
```
Then: `scripts/install.sh --only models` (converts SMPL pkl -> npz, links into models/, records sha256).
Optional: `HF_TOKEN` env var for faster HF downloads.
