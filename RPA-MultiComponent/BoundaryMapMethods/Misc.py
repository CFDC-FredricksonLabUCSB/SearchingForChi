import numpy as np
from scipy.spatial import Delaunay
from sklearn.cluster import KMeans
from scipy.optimize import fsolve
from scipy.interpolate import CubicSpline


def tri_to_cart(upper_apex, left_apex, right_apex):
    """ Converts ternary to Cartesian y coordinates."""
    a = left_apex
    b = right_apex
    c = upper_apex
    return 0.5*((2*b+c)/(a+b+c)), (np.sqrt(3)/2)*(c/(a+b+c))

# convert cartesian to ternary
    
def cart_to_tri(x, y):
    """Converts Cartesian coordinates to ternary coordinates."""
    c = (2 * np.sqrt(3) * y) / 3
    b = (3 * x - np.sqrt(3) * y) / 3
    a = 1 - b - c
    return c,a,b

def find_phase_boundaries(compositions,b_allboundary = True,class_1 = 0,class_2 = 1):
    # Extract compositions and classifications
    compositions_xy = compositions[:, :2]
    classifications = compositions[:, -1]

    # Perform Delaunay triangulation
    tri = Delaunay(compositions_xy)
    class_3 = 1
    if class_1==0 and class_2==1:
        class_3 = 2
    elif class_1 ==1 and class_2==0:
        class_3 = 2
    elif class_1==1 and class_2==2:
        class_3 = 0
    elif class_1==1 and class_2==2:
        class_3 = 0
    # Initialize a set to store phase boundaries
    phase_boundaries = set()
    midpoints = []
    # Iterate through the triangles
    for simplex in tri.simplices:
        # Get the vertices of the triangle
        v0, v1, v2 = simplex

        # Get the classifications of the vertices
        class_v0 = classifications[v0]
        class_v1 = classifications[v1]
        class_v2 = classifications[v2]

        # Check if vertices belong to different phases
        # Check if edge 1 is a phase boundary
        if b_allboundary:

            if class_v0 != class_v1:
                # Mark edge 1 as a phase boundary
                edge1 = tuple(sorted((v0, v1)))
                phase_boundaries.add(edge1)
                # Calculate and store midpoint of edge 1
                midpoints.append((compositions_xy[edge1[0]] + compositions_xy[edge1[1]]) / 2)

            # Check if edge 2 is a phase boundary
            if class_v1 != class_v2:
                # Mark edge 2 as a phase boundary
                edge2 = tuple(sorted((v1, v2)))
                phase_boundaries.add(edge2)
                # Calculate and store midpoint of edge 2
                midpoints.append((compositions_xy[edge2[0]] + compositions_xy[edge2[1]]) / 2)

            # Check if edge 3 is a phase boundary
            if class_v2 != class_v0:
                # Mark edge 3 as a phase boundary
                edge3 = tuple(sorted((v2, v0)))
                phase_boundaries.add(edge3)
                # Calculate and store midpoint of edge 3
                midpoints.append((compositions_xy[edge3[0]] + compositions_xy[edge3[1]]) / 2)

        else:
            if class_v0 != class_v1 and class_v0 != class_3 and class_v1 != class_3:
                # Mark edge 1 as a phase boundary
                edge1 = tuple(sorted((v0, v1)))
                phase_boundaries.add(edge1)
                # Calculate and store midpoint of edge 1
                midpoints.append((compositions_xy[edge1[0]] + compositions_xy[edge1[1]]) / 2)

            # Check if edge 2 is a phase boundary
            if class_v1 != class_v2 and class_v1 != class_3 and class_v2 != class_3:
                # Mark edge 2 as a phase boundary
                edge2 = tuple(sorted((v1, v2)))
                phase_boundaries.add(edge2)
                # Calculate and store midpoint of edge 2
                midpoints.append((compositions_xy[edge2[0]] + compositions_xy[edge2[1]]) / 2)

            # Check if edge 3 is a phase boundary
            if class_v2 != class_v0 and class_v2 != class_3 and class_v0 != class_3:
                # Mark edge 3 as a phase boundary
                edge3 = tuple(sorted((v2, v0)))
                phase_boundaries.add(edge3)
                # Calculate and store midpoint of edge 3
                midpoints.append((compositions_xy[edge3[0]] + compositions_xy[edge3[1]]) / 2)

    midpoints = np.vstack(midpoints)
    midpoints = np.hstack((midpoints,(1-np.sum(midpoints,axis = 1)).reshape(-1,1)))
    return phase_boundaries, midpoints

def reduce_points(compositions, n_clusters):
    # Perform k-means clustering
    kmeans = KMeans(n_clusters=n_clusters)
    kmeans.fit(compositions)
    cluster_centers = kmeans.cluster_centers_
    
    return cluster_centers

def convert_to_one_hot(labels, num_classes):
    """
    Convert a list of class labels to one-hot encoding.
    
    Parameters:
        labels (list): List of class labels.
        num_classes (int): Total number of classes.
    
    Returns:
        numpy.ndarray: One-hot encoded labels.
    """
    labels = np.asarray(labels, dtype=int)
    one_hot_labels = np.zeros((len(labels), num_classes))
    one_hot_labels[np.arange(len(labels)), labels] = 1
    return one_hot_labels


def GetClosestIndex(xlist,x0):
    return np.argmin(np.abs(xlist-x0))
def SecondDerativeTest(d2S2dx,x0):
    if d2S2dx(x0) > 0:
        return True
    else:
        return False

def Assemble_List(x,N):
    x = []
    x.append(0)
    for i in range(N-1):
        x.append(int(i*len(x)/N))
    x.append(len(x)-1)
    return x

class SplineHelper():
    def __init__(self,karray,Sreg):
        self.karray = karray
        Sreg = Sreg
        self.karray_mirror = np.concatenate([-karray[::-1],karray])
        Sreg_mirror = np.concatenate([Sreg[::-1],Sreg])
        CS = CubicSpline(self.karray_mirror,Sreg_mirror)
        dSrg = CS.derivative()
        self.d2Srg = dSrg.derivative()
        initial_guess = Assemble_List(self.karray_mirror,4)
        self.roots = fsolve(dSrg,initial_guess)
        
    def get_kstar(self):
        for i in range(len(self.roots)):
            index_1 = GetClosestIndex(self.karray_mirror,self.roots[i])
            index_2 = GetClosestIndex(self.karray_mirror,-self.roots[i])
            if SecondDerativeTest(self.d2Srg,self.karray_mirror[index_1]) and SecondDerativeTest(self.d2Srg,self.karray_mirror[index_2]):
                return np.abs(self.karray_mirror[index_1])
    def get_kstar_index(self):
        for i in range(len(self.roots)):
            index_1 = GetClosestIndex(self.karray_mirror,self.roots[i])
            index_2 = GetClosestIndex(self.karray_mirror,-self.roots[i])
            if SecondDerativeTest(self.d2Srg,self.karray_mirror[index_1]) and SecondDerativeTest(self.d2Srg,self.karray_mirror[index_2]):
                return GetClosestIndex(self.karray,self.karray_mirror[index_1])

    def get_kmax(self):
        for i in range(len(self.roots)):
            index_1 = GetClosestIndex(self.karray_mirror,self.roots[i])
            index_2 = GetClosestIndex(self.karray_mirror,-self.roots[i])
            if (SecondDerativeTest(self.d2Srg,self.karray_mirror[index_1])+SecondDerativeTest(self.d2Srg,self.karray_mirror[index_2]))==0:
                return np.abs(self.karray_mirror[index_1])
    
    def get_kmax_index(self):
        for i in range(len(self.roots)):
            index_1 = GetClosestIndex(self.karray_mirror,self.roots[i])
            index_2 = GetClosestIndex(self.karray_mirror,-self.roots[i])
            if (SecondDerativeTest(self.d2Srg,self.karray_mirror[index_1])+SecondDerativeTest(self.d2Srg,self.karray_mirror[index_2]))==0:
                return GetClosestIndex(self.karray,self.karray_mirror[index_1])


def compute_margin(P):
    Pmod = np.copy(P)
    #sort by column
    Pmod.sort(axis = 1)
    #return difference of greatest and second greatest
    return Pmod[:,-1]-Pmod[:,-2]
