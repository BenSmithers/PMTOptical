# Using this

## Extracting Transmission Matrices 

See `make_amat.py`

This is the optical transmission matrix. 

Run this on one of the GEANT4 result files for a specific optical arrangement. These should only be based on the arrangement of the light. We'll assume a plane wave of light approaching the PMT at some angle relative to the normal axis. 

We should do this for several zenith angles and then interpolate the resulting matrix between these different angles.

This creates an AMAT (A-matrix) which gets saved into an hdf5 file. 

## Extracting Collection Efficiency (B-Field Effects)

See `extract_ce.py`. 

This should depend only on the magnetic field and the PMT itself. 
We need to divide out the optical effects.

So, this takes an a-matrix and PTF measurement; the alter being one of the pre-processed JSON files. That JSON file gets loaded in, then the optical part gets divided out, and we're left with a generic collection efficiency for that PTF result. 

This produces and F_FACTOR file which gets saved into an HDF5 file. 

## Making Predictions

See `predict_new.py` 

Here, we can finally combine an A-matrix optical simulatino with the PTF extraced F-Factor efficiency to predict the response of the PMT. 