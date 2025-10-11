import networkx as nx
import numpy as np

def compare_graph(G1, G2):
    """Compare two graphs G1 and G2.
    Returns
    -------
    bool
        True if the graphs are the same, False otherwise.
    """
    return nx.is_isomorphic(G1, G2)

def compare_list_of_graphs(Glist1, Glist2):
    """Compare two lists of graphs Glist1 and Glist2.
    Returns
    -------
    bool
        True if the lists are the same, False otherwise.
    """
    if len(Glist1) != len(Glist2):
        return False
    for i in range(len(Glist1)):
        if not compare_graph(Glist1[i], Glist2[i]):
            return False
    return True

def create_homopolymer(NA,species,charge):
    """Returns a graph representation of dodecane solvent.
    Returns
    -------
    G : networkx.Graph
        Graph representation of dodecane.
    """
    G = nx.Graph()
    for i in range(NA):
        G.add_node(i, species=species,charge = charge)
        b2 = 0
        if i > 0:
            G.add_edge(i, i-1, b1=b2, b2=b2)
    return G


#only 
def create_charged_homopolymer(NA,Z,Cloc,species):
    """Returns a graph representation of dodecane solvent.
    Returns
    -------
    G : networkx.Graph
        Graph representation of dodecane.
    """
    G = nx.Graph()
    for i in range(NA):
        if i in Cloc:
            G.add_node(i, species=species,charge=Z)
        else:
            G.add_node(i, species=species,charge=0)
        b2 = 0
        if i > 0:
            G.add_edge(i, i-1, b1=b2, b2=b2)
    return G

def create_salt_solvent(Z,species):
    G = nx.Graph()
    G.add_node(0, species=species,charge = Z)
    return G

#creates geneeric block copolymer of the system 
def create_block_copolymer(Nlist,specieslist,chargelist):
    Ntotal = np.array(np.sum(Nlist))
    G = nx.Graph()
    Ncount = 0
    Ncutoff = Nlist[0]
    for i in range(Ntotal):

        if i<Ncutoff:
            G.add_node(i,species = specieslist[Ncount],charge = chargelist[Ncount])
        else:
            Ncount+=1
            Ncutoff+=Nlist[Ncount]
            G.add_node(i,species = specieslist[Ncount],charge = chargelist[Ncount])
        if i > 0:
            b2 = 1
            G.add_edge(i, i-1, b1=b1, b2=b2)
            b1=b2
        else:
            b1=0
  
    return G

def create_diblock_copolymer(NA,NB):
    """Returns a graph representation of dodecane solvent.
    Returns
    -------
    G : networkx.Graph
        Graph representation of dodecane.
    """
    G = nx.Graph()
    for i in range(NA+NB):
        if i < NA:
            G.add_node(i, species="A",charge = 0)
            b2 = 0
        else:
            G.add_node(i, species="B",charge = 0)
        if i > 0:
            b2 = 1
            G.add_edge(i, i-1, b1=b1, b2=b2)
            b1=b2
        else:
            b1=0
    return G

def create_tetrablock_copolymer(NA1,NB,NA2,NC):
    Ntot = NA1+NB+NA2+NC
    """Returns a graph representation of dodecane solvent.
    Returns
    -------
    G : networkx.Graph
        Graph representation of dodecane.
    """
    G = nx.Graph()
    for i in range(Ntot):
        if i < NA1:
            G.add_node(i, species="A",charge = 0)
            b2 = 0
        elif i < NA1+NB:
            G.add_node(i, species="B",charge = 0)
            b2 = 1
        elif i < NA1+NB+NA2:
            G.add_node(i, species="A",charge = 0)
            b2 = 0
        else:
            G.add_node(i, species="C",charge = 0)
            b2=2
        if i > 0:
            G.add_edge(i, i-1, b1=2, b2=2)
            b1=b2
        else:
            b1=0
    return G



def create_surfactant(ND):
    G = nx.Graph()
    for i in range(ND):
        G.add_node(i, species="D",charge = 0)
        if i > 0:
            G.add_edge(i, i-1, b1=3, b2=3)
    return G



def create_solvent(NS):
    G = nx.Graph()
    for i in range(NS):
        G.add_node(i, species="S",charge = 0)
        if i > 0:
            G.add_edge(i, i-1, b1=4, b2=4)
    return G

def create_nonsolvent(NNS):
    G = nx.Graph()
    for i in range(NNS):
        G.add_node(i, species="N",charge = 0)
        if i > 0:
            G.add_edge(i, i-1, b1=5, b2=5)
    return G

def compute_bond_transition_dgc(b1 , b2, k):
    b = np.mean([b1, b2])
    return np.exp(-k * k * b * b / 6.)
def debye(k2):
    return 2/np.square(k2)*(np.exp(-k2)+k2-1)
