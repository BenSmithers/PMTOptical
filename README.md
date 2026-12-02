# Using this

## Extracting Transmission Matrices 

See `make_amat.py`

This is the optical transmission matrix. 

Run this on one of the GEANT4 result files for a specific optical arrangement. These should only be based on the arrangement of the light. We'll assume a plane wave of light approaching the PMT at some angle relative to the normal axis. 

We should do this for several zenith angles and then interpolate the resulting matrix between these different angles.

## Extracting Collection Efficiency (B-Field Effects)

This should depend only on the magnetic field and the PMT itself. 
We need to divide out the optical effects.

So, this takes an a-matrix and PTF measurement. 

It takes that PTF measurement and divides out the PTF part. 