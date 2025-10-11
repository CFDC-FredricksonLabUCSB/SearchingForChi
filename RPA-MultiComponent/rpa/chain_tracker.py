import numpy as np
import networkx as nx

def sort_charge(Glist,species_to_index,charge_to_index):
    BeadTypes = []
    for G in Glist:
        for node in G.nodes():
            BeadTypes.append([species_to_index[G.nodes[node]['species']],charge_to_index[G.nodes[node]['charge']]])
    BeadTypes = np.unique(BeadTypes,axis=0)
    sort = np.argsort(BeadTypes[:,1])
    return BeadTypes[sort]


def invert_map(map):
    return {v: k for k, v in map.items()}
    
#should move phi to function to specify, we want to precompute this once and allocate it once not multiple times!

class CountChains():
    def __init__(self,Glist,species_to_index,charge_to_index):
        self.Glist = Glist
        self.species_to_index = species_to_index
        self.charge_to_index = charge_to_index
        self.BeadTypes = sort_charge(Glist,species_to_index,charge_to_index)
        self.index_to_species = invert_map(species_to_index)
        self.index_to_charge = invert_map(charge_to_index)
        self.Nlist = []
        for G in self.Glist:
            self.Nlist.append(len(G))
    def getindex(self,species,charge):
        # this function's job is to help manage the salt species and give the index that is needed to compute the form factor 
        s_index = self.species_to_index[species]
        c_index = self.charge_to_index[charge]
        return np.where((self.BeadTypes[:,0] == s_index) & (self.BeadTypes[:,1] == c_index))[0][0]
    def getlenbeadtypes(self):
        return len(self.BeadTypes[:,0])
    def getbeadtypes(self):
        return self.BeadTypes
    def getlenspecies(self):
        return len(np.unique(self.BeadTypes[:,0]))
    def getlencharges(self):
        return len(np.unique(self.BeadTypes[:,1]))
    def getspecies_index(self):
        return self.species_to_index
    def getcharge_index(self):
        return self.charge_to_index
    def getTitle(self,i,j):
        index1 = self.BeadTypes[i,:]
        index2 = self.BeadTypes[j,:]
        charge1 = self.index_to_charge[index1[1]]
        charge2 = self.index_to_charge[index2[1]]
        string = self.index_to_species[index1[0]] 
        if index1[1] != 0:
            
            if charge1 > 0:
                string += '+'
            elif charge1 < 0:
                string += '-'
        string += ' '
        string += self.index_to_species[index2[0]]
        if index2[1] != 0:
            
            if charge2 > 0:
                string += '+'
            elif charge2 < 0:
                string += '-'
        return string
    def getName(self,i):
        index = self.BeadTypes[i,:]
        charge = self.index_to_charge[index[1]]
        string = self.index_to_species[index[0]] 
        if index[1] != 0:
            
            if charge > 0:
                string += '+'
            elif charge < 0:
                string += '-'
        return string
    def getcharge(self,i):
        return self.index_to_charge[self.BeadTypes[i,1]]
    def getspecies(self,i):
        return self.index_to_species[self.BeadTypes[i,0]]
    def getNlist(self):
        return self.Nlist
    def getspecies_index(self,i):
        return self.BeadTypes[i,0]
    def getcharge_index(self,i):
        return self.BeadTypes[i,1]
def return_obj(phi_list,olist):
    element = []
    index = []
    count=0
    for phi,ele in zip(phi_list,olist):
        if phi!=0:
            element.append(ele)
            index.append(count)
        count+=1
    return element,index
def find_matching_rows(original_array, new_array):
    """
    Find rows in the original array that exist in the new array.

    Parameters:
    - original_array: numpy array, the original array to search for rows
    - new_array: numpy array, the array to search within

    Returns:
    - matching_row_indices: list of integers, indices of rows in the original array that exist in the new array
    """
    matching_row_indices = []

    for i in range(len(original_array)):
        if any(np.array_equal(original_array[i], row) for row in new_array):
            matching_row_indices.append(i)

    return matching_row_indices#allows us to dynamically call Count chains and update everything!
class TrackChains(CountChains):
    #this class is used to track and return chain properties in real time
    def __init__(self,Glist,phi_list,species_to_index,charge_to_index):
        #original values will be given prefix o 
        self.o_Glist = Glist
        self.species_to_index = species_to_index
        self.charge_to_index = charge_to_index
        self.Glist,self.chain_list = return_obj(phi_list,self.o_Glist)        
        self.phi_list = [phi_list[i] for i in self.chain_list]
        super().__init__(self.Glist,species_to_index,charge_to_index)
    
    def check_electroneutrality(self,tol=1e-10):
        charge = 0
        for i,G in enumerate(self.Glist):
            chain_charge = 0
            for node in G.nodes():
                chain_charge += G.nodes[node]['charge']
            chain_charge*=self.phi_list[i]
            charge += chain_charge
        if charge<tol:
            charge = 0
        return charge
    def sumphi(self,tol = 1e-10):
        if  tol>np.abs(1-np.sum(self.phi_list)):
            return 1
        return np.sum(self.phi_list)
    
    def update_phi(self,phi_list):
        if len(phi_list) != len(self.o_Glist):
            raise ValueError('phi_list must be the same length as the original Glist')
        self.Glist,self.chain_list = return_obj(phi_list,self.o_Glist)
        self.phi_list = [phi_list[i] for i in self.chain_list]
        super().__init__(self.Glist,self.species_to_index,self.charge_to_index)

    def get_phi(self):
        return self.phi_list    
    def restore(self):
        self.Glist = self.o_Glist
        super().__init__(self.Glist,self.species_to_index,self.charge_to_index)
    def getchains(self):
        return self.chain_list
    def return_list(self,lst):
        return [lst[i] for i in self.chain_list]
    def downsizeFlist(self,Flist):
        original_array = sort_charge(self.o_Glist,self.species_to_index,self.charge_to_index)
        new_array = sort_charge(self.Glist,self.species_to_index,self.charge_to_index)
        matching_row_indices = find_matching_rows(original_array, new_array)
        return_Flist = []
        for i in self.chain_list:
            return_Flist.append(Flist[i][:,matching_row_indices,:][:,:,matching_row_indices])
        return return_Flist
    
