import numpy as np

X = np.array([[0,0], [0,1], [1,0], [1,1]])

print("Expected integer-domain hidden values (ReLU):")
for x in X:
    # Node A: w1=[-900, 962], b=0
    zA = x[0]*(-900) + x[1]*962
    aA = max(0, zA)
    
    # Node B: w1=[900, -962], b=0
    zB = x[0]*900 + x[1]*(-962)
    aB = max(0, zB)
    
    print(f"input {x}: HA_out={aA}, HB_out={aB}")