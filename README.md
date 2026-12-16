This is the main code base supporting the claims and conclusions of our work entitled "Mitochondrial mechanics nucleates axonal jamming and swelling".

Main.py and forces.py are the primary Python files that run the simulations. All mitochondrial and membrane forces are defined in forces.py. 
Main.py imports them and implements them in a main time loop.

Simulation parameters are read from parameters.txt and run using the running_script.sh bash script. 

Force, position, bead ID, and chain ID are output in .npz files in /Trajectories. Due to space limitations, only a subset of the trajectories analyzed in the paper are included here,
namely, those comprising figure 2. 

/Analysis contains all of the analysis scripts used to generate plots in figures 2-6 of the main text, a large portion of the supplemental material, and movie_maker.py which makes image stacks of the simulations from trajectory data.
