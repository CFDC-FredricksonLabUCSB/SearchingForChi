import numpy as np
import networkx as nx

def seperate_charge_return_interaction_matrix(chain_tracker,interactions,karray):
    interaction_matrix = np.zeros((len(karray),chain_tracker.getlenbeadtypes(),chain_tracker.getlenbeadtypes()))
    for i in range(interaction_matrix.shape[1]):
        for j in range(interaction_matrix.shape[2]):
            speciesA = chain_tracker.getspecies(i)
            speciesB = chain_tracker.getspecies(j)
            chargeA = chain_tracker.getcharge(i)
            chargeB = chain_tracker.getcharge(j)
            for k in range(len(interactions)):
                if chargeA == 0 and chargeB == 0:
                    if interactions[k]['type'] == 'chi':
                        if speciesA == interactions[k][0] and speciesB == interactions[k][1]:
                            interaction_matrix[:,i,j] += interactions[k]['value']
                        elif speciesB == interactions[k][0] and speciesA == interactions[k][1]:
                            interaction_matrix[:,i,j] += interactions[k]['value']
                    elif interactions[k]['type'] == 'zeta':
                        interaction_matrix[:,i,j] += interactions[k]['value']
                elif chargeA != 0 and chargeB != 0:
                    if interactions[k]['type']=='electrostatic':
                        #4pi*lb/k^2
                        k2 = np.square(karray)
                        e = ((4*np.pi*interactions[k]['value'])/k2)
                        # netcharge is handled implicitly within G
                        interaction_matrix[:,i,j] += (e)
    return interaction_matrix


def Gamma2(k2,a):
    return np.exp(-k2*np.square(a))**2
def Born_solvation(interact):
    return -interact['lb']/interact['a']/2*(interact['epsA/epsB']-1)



def return_interaction_matrix(chain_tracker,interactions,karray):
    k2 = np.square(karray)
    interaction_matrix = np.zeros((len(karray),chain_tracker.getlenbeadtypes(),chain_tracker.getlenbeadtypes()))
    for i in range(interaction_matrix.shape[1]):
        for j in range(interaction_matrix.shape[2]):
            species_i = chain_tracker.getspecies(i)
            species_j = chain_tracker.getspecies(j)
            charge_i = chain_tracker.getcharge(i)
            charge_j = chain_tracker.getcharge(j)
            for k in range(len(interactions)):
                G2 = 1
                try:
                    G2 = Gamma2(k2,interactions[k]['smear_length'])
                except:
                    G2 = 1

                if interactions[k]['type']=='chi':
                    #chi interaction chiAB and chiBA, this will eventually house the "Born Solvation term"
                    if species_i == interactions[k][0] and species_j == interactions[k][1]:
                        interaction_matrix[:,i,j] += (interactions[k]['value']*G2)
                    elif species_j == interactions[k][0] and species_i == interactions[k][1]:
                        interaction_matrix[:,i,j] += (interactions[k]['value']*G2)
                #apply zetaN interaction to all beads
                elif interactions[k]['type']=='zeta':
                    interaction_matrix[:,i,j] += interactions[k]['value']*G2
                #apply electrostatic interaction charged beads ignore neutral beads
                elif interactions[k]['type']=='electrostatic' and charge_i != 0 and charge_j != 0:
                    #4pi*lb/k^2
                    e = ((4*np.pi*interactions[k]['value'])/k2)
                    netcharge = charge_i * charge_j
                    # netcharge is handled implicitly within G
                    interaction_matrix[:,i,j] += (e*netcharge*G2)
                elif interactions[k]['type']=='born':
                    if species_i == interactions[k][0] and species_j == interactions[k][1]:
                        #sign handled in the function
                        interaction_matrix[:,i,j] += (Born_solvation(interactions[k]['value'])*G2)
                    elif species_j == interactions[k][0] and species_i == interactions[k][1]:
                        interaction_matrix[:,i,j] += (Born_solvation(interactions[k]['value'])*G2)
    return interaction_matrix

