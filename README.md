<p align="center">
  <a href="https://github.com/lenhanpham/CMDView">
    <picture>
      <img src="resources/CMDView-window.png" alt="CMDView" style="width: 50%;">
    </picture>
  </a>
</p>
<p align="center">
  <a href="https://www.rust-lang.org/">
    <img src="https://img.shields.io/badge/Rust-1.85+-orange.svg" alt="Rust">
  </a>
  <a href="https://github.com/lenhanpham/CMDView/actions/workflows/buildandtest.yml">
    <img src="https://github.com/lenhanpham/CMDView/actions/workflows/buildandtest.yml/badge.svg" alt="Build Status">
  </a>
</p>

CMDView (Chemistry, Materials, and Drug Discovery View) is a lightweight 3D molecular and crystal structure viewer for Windows, Linux, and macOS.

## Features

- **Supported Formats**: `XYZ`, `PDB`/`ENT`, `MOL`/`SDF` (V2000 & V3000), `MOL2`, `CIF`/`mmCIF` (with symmetry expansion), **Gaussian** inputs (`.com`, `.gjf`, `.inp`, `.gau`), **Gaussian** / **ORCA** output files (`.log`, `.out`), `.dcd` (CP2K and others), `.gro` / `.xtc` (GROMACS and others), **VASP** (`POSCAR`, `CONTCAR`, `*.vasp`, `XDATCAR`, `vasprun.xml`, `CHGCAR`, `CHG`, `PARCHG`, `LOCPOT`, `ELFCAR`, `AECCAR*`), volumetric scalar grids (`.cube`, `.cub`), and wavefunctions (**Gaussian** `.fchk`/`.fch`, **ORCA** 6+ `.gbw`/`.uno`/`.unso`/`.qro`/`.loc`/`.uco`, and `.molden`/`.molf`/`.mold`/`.molden.input`/`.molden.inp`).
- **GPU-Accelerated 3D Rendering & Automatic CPU Fallback**: Smooth hardware-accelerated rendering across Windows, Linux, and macOS with automatic fallback to pure-CPU rendering on VPS, VM, or headless machines.
- **Materials, Lighting, Effects & Camera (`G`)**: 19 material presets (plastic, metal, brushed metal, chrome, gold, wood, marble, glass, velvet, pearl, toon, and more), 7 studio lighting rigs, soft shadows, ambient occlusion, silhouette outlines, depth cue, perspective/orthographic projection, standard/crystal/bond/plane camera alignments, and 9 saved camera views.
- **Publication Image Render (`Ctrl+R`)**: Export high-resolution PNG images with journal/slide presets, `Fast`, `HQ Raster`, and `Path Traced` modes, optional transparent backgrounds (RGBA), and 16-bit PNG output.
- **Orbitals & Surfaces (`F`)**: Isosurface plotting for molecular orbitals (`s`–`i` shells), electron/spin/post-SCF densities, density differences, ELF, and electrostatic/local potential (ESP/LOCPOT) directly from `.fchk`, `.gbw`, `.molden`, `.cube`, and **VASP** grid files with live isovalue slider preview.
- **Bond Perception**: Single, double, triple, aromatic (dashed or Kekulé), and dative/transition-state (dashed) bonds via valence, bond-length, single-only, or file-defined algorithms.
- **Energy Evolution & Trajectory Plot (`T`)**: Energy evolution vs geometry (Optimization, IRC, Scan, and MD trajectories, including Molden `[GEOCONV]` / `[GEOMETRIES]`).
- **Molecular & Calculation Properties (`P`, `Analyse` → `Properties`)**: Summary metadata (program, method, basis, energies, thermochemistry, dipole, polarizability, symmetry, rotational constants, convergence), atomic partial charge schemes, and Cartesian forces from **Gaussian** / **ORCA** (`.log`, `.out`), **Molden**, and wavefunction files with CSV export.
- **Vibrational Frequencies & IR / Raman Spectra (`V`)**: Normal mode animation, 3D displacement vectors, and IR / Raman spectra from **Gaussian**, **ORCA**, **VASP** (`vasprun.xml`), and **Molden** files.
- **UV-Vis & ECD Spectra (`O`)**: Excited-state analysis and optical spectrum plotting from **Gaussian**, **ORCA** (5 & 6), and **VASP** (`vasprun.xml`).
- **Interactive Measurements**: Click 2 atoms for bond distance (Å), 3 atoms for bond angle (°), or 4 atoms for dihedral angle (°), with centered atom labels, numbers, and 3D coordinate axes.

## Screenshots
## Screenshots

<table align="center">
  <tr>
    <td align="center" valign="middle">
      <img src="resources/screenshots/Orca-orbital-1.png" alt="Orbital 1" height="260">
    </td>
    <td align="center" valign="middle">
      <img src="resources/screenshots/Orca-orbital-2.png" alt="Orbital 2" height="260">
    </td>
  </tr>
  <tr>
    <td align="center" valign="middle">
      <img src="resources/screenshots/Orca-ESP.png" alt="Electrostatic Potential" height="260">
    </td>
    <td align="center" valign="middle">
      <img src="resources/screenshots/175k-atoms.jpg" alt="175k atoms" height="260">
    </td>
  </tr>
</table>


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

Windows users can download prebuilt binaries directly from:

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
| **Drag & drop** | Open or attach a structure, trajectory, or volumetric file |
| **`M`** / **`☰` icon** | Show / hide the left-side options menu |
| **`G`** | Open / close the **Render & Camera** window |
| **`Q`** | Cycle real-time quality (`Performance` → `Balanced` → `High` → `Ultra`) |
| **`C`** | Toggle **Orthographic** / **Perspective** projection |
| **`X`** / **`Y`** / **`Z`** (`+Shift`) | Align camera along `+X` / `+Y` / `+Z` (`Shift` for `-X` / `-Y` / `-Z`) |
| **`H`** | Show / hide hydrogens |
| **`L`** / **`N`** | Toggle centered element labels / atom numbers |
| **`S`** | Cycle display style (`Ball & Stick` → `Sphere` → `Stick`) |
| **`A`** | Toggle 3D coordinate axes |
| **`B`** | Cycle bond-order method (`valence`, `length`, `single`, `from file`) |
| **`Ctrl + B`** | Form a single bond between two selected atoms |
| **`K`** | Toggle Kekulé / aromatic ring display |
| **`U`** | Toggle periodic unit cell box |
| **`T`** | Open / close **Energy Evolution / Trajectory** window |
| **`P`** | Open / close **Molecular Properties** window (`Analyse` → `Properties`) |
| **`V`** | Open / close **Vibrational Frequencies** window |
| **`O`** | Open / close **UV-Vis / ECD** spectrum window |
| **`F`** | Open / close **Surfaces & Orbitals** window |
| **`←`** / **`→`** / **`Home`** / **`End`** / **`Space`** | Step backward / forward / first / last / play-pause trajectory or vibration |
| **`Ctrl + O`** | Open structure, trajectory, output, or volumetric file |
| **`Ctrl + S`** | Save coordinates in place (or open **Save As** for non-coordinate / multi-frame files) |
| **`Ctrl + Shift + S`** | Save coordinates as (`XYZ`, `MOL`/`SDF`, `MOL2`, `CIF`, `PDB`, `GRO`, `VASP POSCAR`, `Gaussian` `.com`/`.gjf`/`.inp`/`.gau`) |
| **`Ctrl + R`** | Render high-resolution publication PNG image |
| **`Ctrl + E`** | Export live visualization (`PNG`, `SVG`, `EPS`, `glTF .glb`) |
| **`I`** | Show / hide **About** dialog (developer, renderer, and version info) |
| **`R`** / **`Esc`** | Reset view / clear selection or cancel active export |

## License

MITNC-1.0

## Contributing

Le Nhan Pham
