import numpy as np
import uproot 
import matplotlib.pyplot as plt 
import os 
from tqdm import tqdm 
from math import pi 
from make_amat import PhotoStatus
from math import sqrt, acos

from glob import glob 

def get_color(n, colormax=3.0, cmap="viridis"):
    """
        Discretize a colormap. Great getting nice colors for a series of trends on a single plot! 
    """
    this_cmap = plt.get_cmap(cmap)
    return this_cmap(n/colormax)

DEBUG = False 
def calculate_norms(theta, _phi):
    A = 0.5*(0.254564663 +  0.254110205)
    C = 0.186002389 

    a = A
    b = A
    c = C

    phi = _phi % (2*pi)
    norm_y = 1.0/np.sqrt(
        1 + ((b/a)*np.cos(phi)/np.sin(phi))**2 + ((b/c)*(np.tan(theta)/np.sin(phi)))**2
    )

    norm_y = np.ones_like(phi)

    if True:
        if isinstance(phi, np.ndarray):
            ones = np.ones_like(phi)
            ones[phi>pi]*=-1
            norm_y*=ones
        else:
            if phi>pi:
                norm_y*=-1

    norm_z = norm_y*(b/c)*np.tan(theta)/np.sin(phi)
    norm_x = norm_y*(b/a)*(np.cos(phi)/np.sin(phi))

    mag = np.sqrt(norm_x**2 + norm_y**2 + norm_z**2)
    norm_x/=mag
    norm_y/=mag
    norm_z/=mag

    return norm_x, norm_y, norm_z 


if __name__=="__main__":

    all_files = glob(
        os.path.join(os.path.dirname(__file__), "..","mPMT","build","vertical_pmt*_cathode*.root")
    )

    all_files = [
        os.path.join(os.path.dirname(__file__), "..","mPMT","build","vertical_pmt2_cathode1.root")
    ]
    all_files = [os.path.join(os.path.dirname(__file__), "..","mPMT","build","output_15-5nm.root")]
    all_files = glob(
        "/Users/bsmithers/software/mPMT/analysis/data/output*.root"
    )
    for fname in all_files:
        plt.clf()

        filepath, name = os.path.split(fname)

        outname = name.replace("root", "png")


        data = uproot.open(
            fname
        )

        h = 4.135667696e-15 # eV Hz^-1
        wavelengths = np.linspace(300, 680, 120)
        energies = (1e9)*(3e8)*h/wavelengths
        for i in range(len(energies)):
            all_photons = data["Photons_{}".format(i)]
            

            angle = []
            state = [] 

            photonID = all_photons["Photon_ID"].array(library="numpy")
            steps = all_photons["Step_Status"].array(library="numpy")
            step_no = all_photons["Step_Number"].array(library="numpy")
            posx = all_photons["PosX"].array(library="numpy")
            posy = all_photons["PosY"].array(library="numpy")
            posz = all_photons["PosZ"].array(library="numpy")+20
            #print("QE: {}".format( np.sum((steps==2).astype(int))/1000000 ))

            rad = np.sqrt(posx**2 + posy**2)

            azimuths = np.arctan2(posy, posx)
            zeniths = np.arctan(posz/rad)

            normx, normy, normz = calculate_norms(zeniths, azimuths)

            dx = np.concatenate(([0,], np.diff(posx)))
            dy = np.concatenate(([0,], np.diff(posy)))
            dz = np.concatenate(([0,], np.diff(posz)))
            step = np.sqrt(dx**2 +dy**2 + dz**2)
            rely = np.arccos((-dx*normx -dy*normy- dz*normz)/step)

            mask = np.logical_and(step_no==2, np.logical_and(np.abs(posz)<250, np.abs(posy)<260))

            angle = rely[mask]
            state = steps[mask]

            #print("Center x {}; Center y {}; Center z {}".format(np.mean(posx[mask]), np.mean(posy[mask]), np.mean(posz[mask])))
            
            if DEBUG:
                fig = plt.figure()
                ax = plt.axes(projection="3d")
                n_plot=500
                ax.plot3D(posx[mask][:n_plot], posy[mask][:n_plot],posz[mask][:n_plot], ls='', marker='.')
                ax.quiver(posx[mask][:n_plot], posy[mask][:n_plot],posz[mask][:n_plot], -dx[mask][:n_plot], -dy[mask][:n_plot],-dz[mask][:n_plot], length=20, normalize=True, color='k')
                ax.quiver(posx[mask][:n_plot], posy[mask][:n_plot],posz[mask][:n_plot], normx[mask][:n_plot], normy[mask][:n_plot],normz[mask][:n_plot], length=20, normalize=True, color='red')
                ax.set_xlabel("X [mm]",size=14)
                ax.set_ylabel("Y [mm]",size=14)
                ax.set_zlabel("Z [mm]",size=14)
                plt.tight_layout()  
                #plt.savefig(os.path.join(os.path.dirname(__file__),"surface_scan_nofit.png"), dpi=400)
                plt.legend()


                def set_axes_equal(ax):
                    '''Make axes of 3D plot have equal scale so that spheres appear as spheres,
                    cubes as cubes, etc..  This is one possible solution to Matplotlib's
                    ax.set_aspect('equal') and ax.axis('equal') not working for 3D.

                    Input
                    ax: a matplotlib axis, e.g., as output from plt.gca().
                    
                    FROM: https://stackoverflow.com/questions/13685386/matplotlib-equal-unit-length-with-equal-aspect-ratio-z-axis-is-not-equal-to
                    '''

                    x_limits = ax.get_xlim3d()
                    y_limits = ax.get_ylim3d()
                    z_limits = ax.get_zlim3d()

                    x_range = abs(x_limits[1] - x_limits[0])
                    x_middle = np.mean(x_limits)
                    y_range = abs(y_limits[1] - y_limits[0])
                    y_middle = np.mean(y_limits)
                    z_range = abs(z_limits[1] - z_limits[0])
                    z_middle = np.mean(z_limits)

                    # The plot bounding box is a sphere in the sense of the infinity
                    # norm, hence I call half the max range the plot radius.
                    plot_radius = 0.4*max([x_range, y_range, z_range])

                    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
                    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
                    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])

                set_axes_equal(ax)

                plt.show()
                plt.close()
            
            state = np.array(state)
            angle = np.array(angle)*180/pi 

            angy_bin = np.linspace(0, 90, 180)
            angy_center = 0.5*(angy_bin[1:] + angy_bin[:-1])

            any_abs = np.logical_or(state==2, state==3)


            transmission = np.histogram(angle[state==0], angy_bin)[0]
            reflection = np.histogram(angle[state==1], angy_bin)[0]
            absorption = np.histogram(angle[any_abs], angy_bin)[0]
            depart = np.histogram(angle[state==6], angy_bin)[0]
            other = np.histogram(angle[state==7], angy_bin)[0]


            norm = transmission+reflection+absorption # +other+depart

            transmission=transmission.astype(float)/norm
            reflection=reflection.astype(float)/norm
            absorption=absorption.astype(float)/norm
            other = other.astype(float)/norm
            depart = depart.astype(float)/norm

            nmask = norm>0 
            


            #plt.stairs(transmission, angy_bin,label="Transmission")
            plt.stairs(absorption, angy_bin, color=get_color(i, len(energies)), alpha=0.50)
        #plt.stairs(reflection, angy_bin,label="Reflection")
        #plt.ylim([0,1.1])
        #plt.stairs(other, angy_bin,label="Other")
        #plt.stairs(depart, angy_bin,label="Depart")
        plt.xlabel("Angle [deg]", size=14)
        plt.legend()
        plt.tight_layout()
        plt.savefig(outname, dpi=400)
        #plt.show()

