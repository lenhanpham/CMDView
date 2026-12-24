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

- **Supported Formats**: `XYZ`, `PDB`/`ENT`, `MOL`/`SDF` (V2000 & V3000), `MOL2`, `CIF`/`mmCIF` (with symmetry expansion), **Gaussian** / **ORCA** output files (`.log`, `.out`), `.dcd` (CP2K and others), `.gro` / `.xtc` (GROMACS and others), **VASP** (`POSCAR`, `CONTCAR`, `*.vasp`, `XDATCAR`, `vasprun.xml`, `CHGCAR`, `CHG`, `PARCHG`, `LOCPOT`, `ELFCAR`, `AECCAR*`), volumetric scalar grids (`.cube`, `.cub`), and wavefunctions (`.fchk`, `.fch`, `.molden`, `.molf`).
- **Pure-CPU 3D Rendering**: Per-pixel depth-buffered spheres and 3D bond cylinders with anti-aliasing, CPK coloring, and both ball-and-stick and sphere (van der Waals) modes.
- **Bond Perception**: Single, double, triple, aromatic (dashed or Kekulé), and dative/transition-state (dashed) bonds via valence, bond-length, single-only, or file-defined algorithms.
- **Energy Evolution & Trajectory Plot**: Energy evolution vs geometry (Optimisation, IRC, and Scanning).
- **Vibrational Frequencies & IR and Raman Spectra**: Visualisation of vibrational modes and IR spectra.
- **UV-Vis & ECD Spectra (TD-DFT / TDA & VASP)**: Excited-state analysis and optical spectrum plotting from **Gaussian**, **ORCA** (5 & 6), and **VASP** (`vasprun.xml` dielectric tensor / optical transitions).
- **Orbitals**: isosurface plotting for molecular orbitals, electron/spin/post-SCF densities, density differences, ELF, and electrostatic/local potential (ESP/LOCPOT) from `.cube`/`.cub`, `.fchk`/`.fch`, `.molden`, and periodic **VASP** (`CHGCAR`, `CHG`, `PARCHG`, `LOCPOT`, `ELFCAR`, `AECCAR*`) files.
- **Publication Export & Save**: Export high-resolution PNG images at custom DPI (default `300` DPI, `P` / `Ctrl+P`) and save coordinates to `XYZ`, `MOL`, `MOL2`, `CIF`, `PDB`, `GRO`, or `VASP POSCAR` (`E` / `Ctrl+S`).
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
| **`T`** | Open / close separate **Energy Evolution / Trajectory** window (Gaussian/ORCA Opt, IRC, Scan; VASP `vasprun.xml` / `XDATCAR`; multi-frame `XYZ`/`PDB`/`GRO`; `DCD`/`XTC`; click **`CSV`** / **`C`** for CSV or **`Coords`** / **`S`** to save frame coordinates) |
| **`V`** | Open / close separate **Vibrational Frequencies** window (Gaussian/ORCA and VASP `vasprun.xml` modes, editable **`Scale`** factor, animation, 3D vectors, **`IR`**/**`Raman`** spectrum window, **`CSV`** export) |
| **`O`** | Open / close separate **UV-Vis / ECD** spectrum & excited-state window (Gaussian/ORCA TD-DFT/TDA, VASP `vasprun.xml`; switch **`UV-Vis`** / **`ECD`**, **`nm`** / **`eV`**, **`Gauss`** / **`Lorentz`**, editable FWHM, spin/polarization filter, **`PNG`** / **`CSV`** export) |
| **`F`** | Open / close separate **Surfaces** window (`.cube`/`.cub`, `.fchk`/`.fch`, `.molden`, and VASP `CHGCAR`/`LOCPOT`/`ELFCAR`/`PARCHG` orbitals, densities, mapped potentials, computed ESP, appearance presets, grid/density arithmetic, and `.cube` export; dropping a matching file attaches it) |
| **`←`** / **`→`** / **`Home`** / **`End`** / **`Space`** | Step backward / forward / first / last / play-pause trajectory (in either window) |
| **`P`** / **`Ctrl + P`** | Export publication PNG image (custom DPI prompt, default `300`) |
| **`E`** / **`Ctrl + S`** | Save coordinates (`XYZ`, `MOL`, `MOL2`, `CIF`, `PDB`, `GRO`, `VASP POSCAR`) |
| **`I`** | Show / hide developer and version info |
| **`R`** / **`Esc`** | Reset view / clear selection |

## License

Not decided

## Contributing

Le Nhan Pham
