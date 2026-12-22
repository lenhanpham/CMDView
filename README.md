<p align="center">
  <a href="https://github.com/lenhanpham/CMDView">
    <picture>
      <img src="resources/CMDView-window.png" alt="CMDView" style="width: 50%;">
    </picture>
  </a>
</p>
<p align="center">
  <a href="https://www.rust-lang.org/">
    <img src="https://img.shields.io/badge/Rust-1.70+-orange.svg" alt="Rust">
  </a>
  <a href="https://github.com/lenhanpham/CMDView/actions/workflows/build.yml">
    <img src="https://github.com/lenhanpham/CMDView/actions/workflows/build.yml/badge.svg" alt="Build Status">
  </a>
</p>

CMDView (Chemistry, Materials, and Drug Discovery View) is a lightweight 3D molecular and crystal structure viewer.

## Features

- **Supported Formats**: `XYZ`, `PDB`/`ENT`, `MOL`/`SDF` (V2000 & V3000), `MOL2`, `CIF`/`mmCIF` (with symmetry expansion), and **Gaussian** / **ORCA** output files (`.log`, `.out`).
- **Pure-CPU 3D Rendering**: Per-pixel depth-buffered spheres and 3D bond cylinders with anti-aliasing, CPK coloring, and both ball-and-stick and space-fill (van der Waals) modes.
- **Bond Perception**: Single, double, triple, aromatic (dashed or Kekulé), and dative/transition-state (dashed) bonds via valence, bond-length, single-only, or file-defined algorithms.
- **Energy Evolution & Trajectory Plot**: Extract all steps and energies from **Gaussian** and **ORCA** **Geometry Optimization**, **IRC**, and **PES Scan** outputs—as well as multi-frame **XYZ** and **PDB** trajectories (`T`)—displayed in a separate interactive window where clicking any point jumps to its 3D geometry with live bond updates and measurements.
- **Vibrational Frequencies & IR Spectrum**: Animate harmonic vibrational modes (including imaginary TS modes) from **Gaussian** and **ORCA** outputs in a separate Chemcraft-style window (`V`), with mode symmetry, IR intensities, an editable frequency **scaling factor** (`Scale:`, default `1.0000`), adjustable amplitude, 3D displacement vector arrows (`Vec`), an interactive **IR Spectrum** window (`IR`, Absorption / Transmittance % + PNG export), and CSV export.
- **Publication Export & Save**: Export high-resolution PNG images at custom DPI (default `300` DPI, `P` / `Ctrl+P`) and save coordinates to `XYZ`, `MOL`, `MOL2`, `CIF`, or `PDB` (`E` / `Ctrl+S`).
- **Interactive Measurements**: Click 2 atoms for bond distance (Å), 3 atoms for bond angle (°), or 4 atoms for dihedral angle (°), with centered atom labels, numbers, and 3D coordinate axes.

## Quick Start

```bash
# Clone the repository
git clone https://github.com/lenhanpham/CMDView
cd CMDView

# Build in release mode
cargo build --release

# Run all tests
cargo test

# Open a structure file (or launch and drag-and-drop a file into the window)
cargo run --release -- tests/C2H4.xyz
```

Windows users can download the binary file and run it directly on your windows
[https://github.com/lenhanpham/CMDView/releases](https://github.com/lenhanpham/CMDView/releases/)

## Controls

| Input | Action |
| --- | --- |
| **Left drag** | Rotate 3D structure |
| **Right drag** / **Shift + Left drag** | Pan |
| **Scroll wheel** | Zoom in / out |
| **Left click (atom)** | Select atoms to measure distance (2), angle (3), or dihedral (4) |
| **Left click (bond)** | Cycle bond order (`single` → `double` → `triple` → `single`) |
| **Double left-click (bond)** | Convert bond to a dative / transition-state (dashed) bond |
| **Right click (bond)** | Delete the bond |
| **Drag & drop** | Open a structure file |
| **`M`** / **`☰` icon** | Show / hide the left-side options menu |
| **`H`** | Show / hide hydrogens |
| **`L`** / **`N`** | Toggle centered element labels / atom numbers |
| **`S`** | Cycle display style (`Ball & Stick` → `Sphere` → `Stick`) |
| **`A`** | Toggle 3D coordinate axes |
| **`B`** | Cycle bond-order method (`valence`, `length`, `single`, `from file`) |
| **`Ctrl + B`** | Form a single bond between two selected atoms |
| **`K`** | Toggle Kekulé / aromatic ring display |
| **`T`** | Open / close separate **Energy Evolution / Trajectory** window (Gaussian/ORCA Opt, IRC, Scan, and multi-frame XYZ/PDB; click **`CSV`** or press **`C`** to export CSV) |
| **`V`** | Open / close separate **Vibrational Frequencies** window (Gaussian/ORCA modes, editable **`Scale`** factor, animation, 3D vectors, **`IR`** spectrum window, **`CSV`** export) |
| **`←`** / **`→`** / **`Home`** / **`End`** / **`Space`** | Step backward / forward / first / last / play-pause trajectory (in either window) |
| **`P`** / **`Ctrl + P`** | Export publication PNG image (custom DPI prompt, default `300`) |
| **`E`** / **`Ctrl + S`** | Save coordinates (`XYZ`, `MOL`, `MOL2`, `CIF`, `PDB`) |
| **`I`** | Show / hide developer and version info |
| **`R`** / **`Esc`** | Reset view / clear selection |

## License

Not decided

## Contributing

Le Nhan Pham
