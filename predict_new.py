import os 
import h5py as h5 
import numpy as np 
import matplotlib.pyplot as plt 
from math import pi 
from utils import ipv_wrapper

def predict_result(amat:str, f_factor:str):
    a_data = h5.File(amat)
    a_x =np.array(a_data["x_center"][:])
    a_y = np.array(a_data["y_center"][:])
    a_matrix = np.array(a_data["a_matrix"][:])

    f_data = h5.File(f_factor) 
    f_x = np.array(f_data["x_pos"][:])
    f_y = np.array(f_data["y_pos"][:])
    f_vector = np.array(f_data["f_vector"])

    if len(a_x)!=len(f_x):
        raise ValueError("Differing number of zenith angles in matrices: {} in A, {} in F".format(len(a_x), len(f_x)))
    
    if len(a_y)!=len(f_y):
        raise ValueError("Differing number of zimuth angles in matrices: {} in A, {} in F".format(len(a_y), len(f_y)))
    
    if len(a_matrix)!=len(f_vector):
        raise ValueError("Incorrect shapes for A-Matrix and F-Vector ({} and {})".format(np.shape(a_matrix), np.shape(f_vector)))
    
    predicted = np.matmul(a_matrix, f_vector)

    x_bins = np.array(a_data["x_edge"])
    y_bins = np.array(a_data["y_edge"])
    x_center = 0.5*(x_bins[1:] + x_bins[:-1])
    y_center =0.5*(y_bins[1:] + y_bins[:-1])

    reshaped = predicted.reshape(39, 40).T
    print(np.shape(x_bins))
    visible = ipv_wrapper(x_center, y_center, -pi/4, pi/2)
    print(np.shape(visible))
    #reshaped[visible<0]=0

    plt.pcolormesh(x_bins, y_bins, reshaped, vmin=0, vmax=0.5, cmap='inferno')
    plt.colorbar()
    plt.xlabel("cos(zenith)",size=14)
    plt.ylabel("Azimuth [deg]", size=14)
    #plt.gca().set_aspect('equal')
    plt.tight_layout()
    plt.savefig("./plots/prediction_0.png", dpi=400)
    plt.show()

if __name__=="__main__":
    if True:
        import argparse
        parser = argparse.ArgumentParser(
                        prog='A-Matrix Builder')
        
        parser.add_argument('--amat')
        parser.add_argument('--f_factor')

        args = parser.parse_args()

        if not os.path.exists(args.amat):
            raise IOError("A-Matrix file not found: {}".format(args.amat))
        if not os.path.exists(args.f_factor):
            raise IOError("F-Factor File not found: {}".format(args.f_factor))
        

        predict_result(args.amat, args.f_factor)

