import numpy as np
def Rescale(NS1,NI,NS2,NV,NDesired):
    N = NS1+NI+NS2+NV
    return int(NS1/N*NDesired),int(NI/N*NDesired),int(NS2/N*NDesired),int(NV/N*NDesired)
