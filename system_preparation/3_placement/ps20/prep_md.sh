#!/bin/bash

# ion concentration and what should they replace
ion_conc=0.15
ion_repl=25

# name and length of the plastic to search for
plast=$1
len=$2

# set up the structure
mkdir md
mkdir plumed
cp ~/project/mdps/prot_plastic/* .
cp ~/project/scripts/prot_plastic/* .
mv 12gpu_submit md/

# Correct this line below so that a correct folder and topology files are chosen
cp ~/project/protein/* .
cp ~/project/plastic/$plast/$plast$len/plastic.itp .
cp -r ~/project/charmm27.ff .

# change the topol.top file so that the plastic molecule is added
# the plastic needs to be added to the [molecules] section to the last line
echo "$plast$len	1" >> topol.top

# put in a box, solvate
gmx editconf -f conf.pdb -bt triclinic -d 1.5 -o box.gro &> prep.log
gmx solvate -cs -cp box.gro -p topol.top -o solve.gro &>> prep.log

# energy minimisation (emw)
gmx grompp -f emw.mdp -c solve.gro -p topol.top -o emw.tpr -maxwarn 2 &>> prep.log
sbatch submit_emw
while [ ! -e "emw.gro" ]; do
echo "Emw in progress..."
sleep 30
done

# add ions
gmx grompp -f emw.mdp -c emw.gro -p topol.top -o ion.tpr -maxwarn 1 &>> prep.log
echo $ion_repl  | gmx genion -s ion.tpr -p topol.top -neutral -conc $ion_conc -o ion.gro &>> prep.log

# em with ions
gmx grompp -f em.mdp -c ion.gro -p topol.top -o em.tpr &>> prep.log
sbatch submit_em
while [ ! -e "em.gro" ]; do
echo "Em in progress..."
sleep 30
done

# water equilibration (position restraint run)
gmx grompp -f posre.mdp -c em.gro -r em.gro -p topol.top -o posre.tpr -maxwarn 3 &>> prep.log
sbatch submit_posre
while [ ! -e "posre.gro" ]; do
echo "Posre in progress..."
sleep 30
done

# final equilibration
gmx grompp -f md.mdp -c posre.gro -p topol.top -o md/md.tpr &>> prep.log
cd md
sbatch 12gpu_submit
