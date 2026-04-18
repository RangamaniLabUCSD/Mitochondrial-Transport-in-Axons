#!/bin/bash

#Define parameter and main python file
PARAMETERS="parameters.txt"
PROGRAM="./main.py"

#Number of simulations per line of parameters in parameters.txt
NUM_SIMS=3

#Read the parameter file line by line
while IFS= read -r line || [[ -n "$line" ]]; do

  #Loop over simulation index
  for ((i=1; i<=$NUM_SIMS; i++)); do
    #Output run statement and pass parameter values into main to be read by sys.argv()
    echo "Running: $EXECUTABLE $line (Run $i of $NUM_SIMS)"
    python $PROGRAM $line &
  done
done < "$PARAMETERS"

wait