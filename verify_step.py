import numpy as np

X = np.array([[0,0], [0,1], [1,0], [1,1]])

print("Expected integer-domain hidden values (Step):")
for x in X:
    # Node A: w1=[-1604, 1543], b=-42
    zA = x[0]*(-1604) + x[1]*1543 - 42
    aA = 1 if zA > 0 else 0
    
    # Node B: w1=[350, -1034], b=-3
    zB = x[0]*350 + x[1]*(-1034) - 3
    aB = 1 if zB > 0 else 0
    
    print(f"input {x}: HA_out={aA}, HB_out={aB}")