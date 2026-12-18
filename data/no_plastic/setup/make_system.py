"""
Build the no-plastic system without the third Ca2+ ion (CAL 402) of each chain, starting
from the final frame of Filip's 200 ns equilibration md
(/home/fkopczynski/results/protein_Ca/md/md.gro, with velocities).

Why: only EC1 is simulated, so the third interdomain Ca2+ site is incomplete (2 protein
ligands). Both 402 ions left their site within 1 ns of that md; one then sat on chain A
Asp1 next to the TRP2-A anchor (and bridges the chains in 5 of the 1D BUQ windows). The
plastic systems never had this ion.

Changes (everything else is Filip's no-plastic setup, copied unchanged):
  structure   remove the two CAL 402 atoms and the 4 Cl- ions farthest from the protein
              (keeps the system neutral: -2 Ca2+, -4 Cl-); velocities kept; atoms renumbered
  topology    topol.top: CL 142 -> 138 (SOL and NA unchanged)
              topol_Ion_chain_C/D.itp: the CAL 402 atom removed (atoms renumbered)
              posre_Ion_chain_C/D.itp: 2 entries
  copied      topol_Protein_chain_A/B.itp, posre_Protein_chain_A/B.itp
  force field charmm27.ff from the GROMACS installation (Filip's folder has no local copy)
Nothing is written into Filip's directories.

Writes here: system.gro, topol.top, the itp files, make_system.log.
Run with: conda run -n traj_analysis python make_system.py
"""

import os
import re
import shutil

import numpy as np
import mdtraj as md

SRC = "/home/fkopczynski/results/protein_Ca"
HERE = os.path.dirname(os.path.abspath(__file__))
N_CL_REMOVE = 4
log = []


def say(msg):
    print(msg)
    log.append(msg)


# --- structure
lines = open(os.path.join(SRC, "md", "md.gro")).read().splitlines()
title, n_atoms, atoms, box = lines[0], int(lines[1]), lines[2:-1], lines[-1]
assert len(atoms) == n_atoms, (len(atoms), n_atoms)
resname = [l[5:10].strip() for l in atoms]
resnr = [int(l[0:5]) for l in atoms]
cal402 = [i for i in range(n_atoms) if resname[i] == "CAL" and resnr[i] == 402]
assert len(cal402) == 2, cal402

traj = md.load(os.path.join(SRC, "md", "md.gro"))
top = traj.topology
cl = np.array([a.index for a in top.atoms if a.residue.name == "CL"])
prot = top.select("protein")
d = md.compute_distances(traj, [[c, p] for c in cl for p in prot[::3]]).reshape(len(cl), -1).min(axis=1)
far = cl[np.argsort(-d)[:N_CL_REMOVE]]
say(f"md.gro: {n_atoms} atoms, box {box.split()[:3]}")
say(f"removing CAL 402 atoms (0-based) {cal402}")
say(f"removing {N_CL_REMOVE} Cl- farthest from the protein: atoms {sorted(far.tolist())}, "
    f"min distance to protein {np.sort(d)[::-1][:N_CL_REMOVE].round(2).tolist()} nm "
    f"(all Cl-: {d.min():.2f}-{d.max():.2f} nm)")
remove = set(cal402) | set(far.tolist())
kept = [l for i, l in enumerate(atoms) if i not in remove]
out = [title + " (CAL 402 x2 and 4 Cl- removed)", f"{len(kept):5d}"]
for k, l in enumerate(kept, 1):
    out.append(l[:15] + f"{k % 100000:5d}" + l[20:])
out.append(box)
open(os.path.join(HERE, "system.gro"), "w").write("\n".join(out) + "\n")
say(f"system.gro: {len(kept)} atoms")

# --- topology
top_txt = open(os.path.join(SRC, "topol.top")).read()
new_top, n = re.subn(r"^(CL\s+)142\s*$", r"\g<1>138", top_txt, flags=re.M)
assert n == 1, "CL line not found"
open(os.path.join(HERE, "topol.top"), "w").write(new_top)
say("topol.top: CL 142 -> 138 (SOL 48587, NA 136 unchanged)")

for chain in "CD":
    itp = open(os.path.join(SRC, f"topol_Ion_chain_{chain}.itp")).read().splitlines()
    res, in_atoms, k = [], False, 0
    for l in itp:
        if re.match(r"^\s*\[\s*atoms\s*\]", l):
            in_atoms = True
        elif re.match(r"^\s*\[", l):
            in_atoms = False
        f = l.split()
        if in_atoms and len(f) >= 8 and not l.lstrip().startswith(";"):
            if f[1] == "CAL" and f[2] == "402":
                continue
            k += 1
            l = f"{k:6d}{l[6:]}" if l[:6].strip().isdigit() else l
            l = re.sub(r"^(\s*\d+\s+\S+\s+\d+\s+\S+\s+\S+\s+)\d+", lambda m: m.group(1) + str(k), l)
        if in_atoms and "residue 402" in l:
            continue
        res.append(l)
    open(os.path.join(HERE, f"topol_Ion_chain_{chain}.itp"), "w").write("\n".join(res) + "\n")
    posre = open(os.path.join(SRC, f"posre_Ion_chain_{chain}.itp")).read().splitlines()
    kept_p, idx = [], 0
    for l in posre:
        f = l.split()
        if len(f) == 5 and f[0].isdigit():
            idx += 1
            if idx == 2:          # atom 2 was CAL 402
                continue
            l = f"{len([x for x in kept_p if x.split() and x.split()[0].isdigit() and len(x.split()) == 5]) + 1:6d}{l[6:]}"
        kept_p.append(l)
    open(os.path.join(HERE, f"posre_Ion_chain_{chain}.itp"), "w").write("\n".join(kept_p) + "\n")
    say(f"topol_Ion_chain_{chain}.itp / posre_Ion_chain_{chain}.itp: CAL 402 removed ({k} Ca left)")

for f in ["topol_Protein_chain_A.itp", "topol_Protein_chain_B.itp", "posre_Protein_chain_A.itp",
          "posre_Protein_chain_B.itp"]:
    shutil.copy2(os.path.join(SRC, f), HERE)
say("copied protein itp/posre files from " + SRC + " (charmm27.ff: GROMACS' built-in copy, as in Filip's runs)")
open(os.path.join(HERE, "make_system.log"), "w").write("\n".join(log) + "\n")
