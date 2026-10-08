# Gaussian Splatting Reconstruction Workflow

This experiment documents a Nerfstudio-based workflow for reconstructing a
real object or scene from photographs using Gaussian Splatting.

## Workflow

```text
30–50 photographs
        ↓
COLMAP camera / pose estimation
        ↓
Nerfstudio dataset
        ↓
Splatfacto training
        ↓
Interactive viewer / render
```

## Run

Put your own photographs in:

```text
photos/
```

Then:

```bash
chmod +x quickstart.sh
./quickstart.sh
```

Windows users can run the commands from the script individually in a
compatible environment.

## Important scope

This repository does **not** contain a trained 3D reconstruction. The code
uses Nerfstudio's `splatfacto` implementation; it is a workflow/integration
experiment rather than a custom Gaussian Splatting implementation.

A real reconstruction result would make this experiment substantially stronger
as a portfolio case study.
