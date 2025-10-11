import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

def DrawSystem(Glist, species_to_index,key):
    fig,ax = plt.subplots(1,len(Glist),figsize=(6*len(Glist), 6))
    colorlist = ['r', 'b', 'g', 'grey', 'c', 'm', 'y']

    for i, G in enumerate(Glist):
        try:
            pos = nx.spring_layout(G)
            species_list = [G.nodes[node][key] for node in G.nodes()]
            #convert speceis to index
            node_colors = [colorlist[species_to_index[species_list[i]]] for i in range(len(species_list))]
            nx.draw(G, pos, ax=ax[i], with_labels=True, node_color=node_colors)
            ax[i].set_title('G{}'.format(i+1))
            ax[i].set_title('G{}'.format(i+1))
        except:
            pos = nx.spring_layout(G)
            species_list = [G.nodes[node][key] for node in G.nodes()]
            #convert speceis to index
            node_colors = [colorlist[species_to_index[species_list[i]]] for i in range(len(species_list))]
            nx.draw(G, pos, ax=ax, with_labels=True, node_color=node_colors)
            ax.set_title('G{}'.format(i+1))
            ax.set_title('G{}'.format(i+1))
    return fig
    
def plotFormFactor(Flist,karray,Ctrack,index):
    for i in range(len(Flist)):
        if i!=index:
            continue
        shape = np.shape(Flist[i])
        fig,ax = plt.subplots(shape[1],shape[2],figsize = (shape[1]*5,shape[2]*5))
        for j in range(shape[1]):
            for k in range(shape[2]):
                ax[j,k].plot(karray,Flist[i][:,j,k])
                ax[j,k].set_title(f'{Ctrack.getTitle(j,k)}')
                fig.tight_layout()
    return fig
