# System preparation

This folder holds the input files used to build the polystyrene (PS) chains, to
equilibrate each chain alone in water, and to place it next to the VE-cadherin dimer.
The resulting start structures and topologies of the umbrella sampling are in
`data/PS<N>/setup/` and `data/common_setup/` (see `data/README.md`).

```
system_preparation/
├── environment_amber.yml      conda environment for step 1
├── 1_plastic_building/        PS chain → AMBER/GAFF parameters → GROMACS topology
├── 2_plastic_equilibration/   PS chain alone in water
│   ├── emw.mdp, em.mdp, posre.mdp, md.mdp    the same for all lengths
│   └── ps10/, ps20/, ps40/    topol.top, ps<N>_GMX.gro
└── 3_placement/               PS chain next to the protein
    ├── put_together.py, protein.pdb          the same for all lengths
    └── ps10/, ps20/, ps40/    equilibrated plastic.pdb, setup script
```

Each file is stored only once. The plastic topologies are `data/PS<N>/setup/plastic.itp`
(`ps20.itp` for PS20), and the CHARMM27 force field is `data/common_setup/charmm27.ff/`.

## Software

- **Step 1:** AmberTools 23.3 and acpype 2023.10.27 from conda-forge, in the conda
  environment `amber` (`environment_amber.yml`):
  ```
  conda env create -f environment_amber.yml
  ```
- **Steps 2 and 3:** GROMACS 2019.4 for the setup tools (`editconf`, `solvate`, `grompp`,
  `genion`) and GROMACS 2020.4 for `mdrun`.
- **`put_together.py`:** Python 3.12 with mdtraj 1.9.9, numpy 1.26 and matplotlib.

The scripts are the original ones. They still contain the paths, SLURM settings and
module commands of the original cluster (e.g. `~/project/...`, `spack load`), which
have to be adapted before use.

## 1. Building the PS chains (`1_plastic_building/`)

```
./gen.sh -p ps -l <N>        # submit_gen runs it on the cluster
```

- `ps.mol2` (neutral PS monomer) and `ps_carb.mol2` (carboxylated PS monomer) get
  AM1-BCC charges with `antechamber`.
- `prepgen` makes head, middle and tail residues from them with the `mainchain.*` files:
  `HPS`, `PS`, `TPS` (neutral) and `HSC`, `PSC`, `TSC` (carboxylated). The resulting
  `.prepi` files are included for reference; `gen.sh` writes them again.
- `tleap` (GAFF) builds the chain `HPS – PSC – PS – PSC – … – PS – TSC`: every second
  monomer is carboxylated, so the net charge is −N/2 (−5, −10, −20).
- `acpype` converts it to GROMACS: `ps<N>_GMX.gro` and the plastic itp.

PS10 and PS20 were built with earlier versions of this procedure (PS20 by running the
same tools by hand). All three chains have the same residues and the same atomic
charges.

`gen.sh` prints `[: missing ']'` at the check of the `-p` value. The message is
harmless: the script continues normally.

## 2. Equilibrating the PS chains in water (`2_plastic_equilibration/`)

`ps<N>_GMX.gro` → box with 1.5 nm to the edge → TIP3P water → `emw.mdp` → Na⁺/Cl⁻ to
neutral + 0.15 M (`genion`) → `em.mdp` → `posre.mdp` → `md.mdp` (50 ns, 300 K).
These steps are the GROMACS part of `gen.sh`.

- `ps<N>/topol.top` is the topology after `genion`, so it matches the simulated system.
- **Length.** PS10 50 ns, PS20 100 ns, PS40 150 ns. PS20 and PS40 were extended in
  steps of 50 ns: a `.tpr` extended by 50 ns, continued from the checkpoint
  (`mdrun -s 50ns.tpr -cpi md.cpt -deffnm md`).
- **`posre.mdp`.** acpype also writes `posre_ps<N>.itp`, but it is not included in the
  topology. The PS chain was therefore not restrained in this step, and the file is not
  included here.

The last frame of each run is the equilibrated chain (`3_placement/ps<N>/plastic.pdb`).

## 3. Placing the PS chain next to the protein (`3_placement/`)

**`put_together.py`** (run in `prot_pl/` next to `protein.pdb` and the chain's
`plastic.pdb`):

1. It moves the centre of the PS chain to 2.5 nm from the centre of chain B. The
   direction is perpendicular to the vector chain A centre → chain B centre and to the
   vector between the Cα atoms of resid 17 and resid 4.
2. It rotates the chain by random angles around x, y and z, and writes protein + plastic
   to `conf.pdb`.
3. If a plastic atom is within 0.5 nm of a protein heavy atom, it tries one more random
   rotation; if that also overlaps, it moves the chain 0.001 nm further out and repeats.

The angles are random without a fixed seed, so a new run gives a different placement.
The placements used in the paper are `data/PS<N>/setup/box.gro` (`conf.pdb` in its
box). The script copies `../plastic/md/plastic.pdb`; for PS20 and PS40 the equilibrated
chain (end of the extension) was copied to `prot_pl/` by hand.

**Setup scripts:** `ps10/proplastprep.sh`, `ps20/prep_md.sh`, `ps40/proplastprep.sh`.
They do `conf.pdb` → cubic box with 2.0 nm to the edge → TIP3P water → `emw.mdp` → ions
(neutral + 0.15 M) → `em.mdp` → `posre.mdp` → `md.mdp`. The mdp files and topologies
for these steps are in `data/common_setup/` and `data/PS<N>/setup/`.

- In `ps20/prep_md.sh` the box line reads `-bt triclinic -d 1.5`. The PS20 system was
  set up with `-bt cubic -d 2.0`, like PS10 and PS40 (GROMACS log of the setup).
- The PS10 equilibration of the protein–plastic system was rerun from the same md
  `.tpr` (see `data/README.md`).
