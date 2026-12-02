# AI-Guiders Python Physics (`python-physics`)

**Reference Python & Verilog RTL Implementation of Discrete Quantum Mechanics (DQM) on the 12-Neighbor Cuboctahedral Lattice $O_2(3) \times \mathbb{Z}_{512}$**

`python-physics` contains the reference Python cellular automaton engine (`mt_ca`), the first-principles verification suites (`verify_checks`, `verify_principles.py`), the two-surface ISM blanket and WNM thermal models (`blanket/`, `data/`), kitchen-bench & cleanroom CAD/PCB/telemetry tooling (`tools/`, `hardware/`), and the 72-bit reversible Verilog RTL testbench (`hardware/cuboctahedron_carrier_asic.v`).

## Repository Structure

- **`mt_ca/`**: Core 12-neighbor cuboctahedral ($O_2(3)$) cellular automaton over the 9-bit phase ring $\mathbb{Z}_{512}$ (72-bit two-tick reversible Verlet cell), discrete rotator $(\mathcal{C}_3, \mathcal{S}_3)$, Heisenberg deadband gate ($\Delta\varphi_{\mathrm{disc}} = 41$), Pauli ceiling ($\Phi_{\mathrm{Pauli}} = 256$), and macro $T$-layer readout.
- **`verify_checks/` & `verify_principles.py`**: First-principles verification suites (`gate`, `floor0`, `floor1`, `alpha`, `units`, `carrier`, `qm`, `cosmology`, `instruments`, `m_evolution_open`, `t_macro`).
- **`hardware/`**: Synthesizable branchless 72-bit reversible Verilog-2012 RTL (`cuboctahedron_carrier_asic.v`), Tang Nano 9K FPGA script, SPICE netlist, OpenSCAD/STL 12-coil frame, and MCP hardware server.
- **`tools/`**: Standalone physical probes, Gerber/netlist generators, waveform synthesizer, and archiver tools.
- **`tests/`**: `pytest` verification test suite.

## Quick Start & Verification

```bash
pip install -r requirements.txt
python verify_principles.py --device cpu --suite gate --suite floor0 --suite alpha --suite units --suite carrier --suite qm
python -m pytest -q
```

## Icarus Verilog RTL Verification

```bash
iverilog -g2012 -o carrier_tb.vvp hardware/cuboctahedron_carrier_asic.v
vvp carrier_tb.vvp
```

## Documentation & Books Portal

The full 5-book monograph series, 8 historical Making-Of volumes, and 11 bilingual scientific papers are published at:
- **Portal:** [https://ai-guiders.github.io/discrete-quantum-mechanics/](https://ai-guiders.github.io/discrete-quantum-mechanics/)
- **Umbrella Repository:** [https://github.com/AI-Guiders/discrete-quantum-mechanics](https://github.com/AI-Guiders/discrete-quantum-mechanics)
