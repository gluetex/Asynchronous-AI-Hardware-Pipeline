import numpy as np

# Inputs
X = np.array([[0,0], [0,1], [1,0], [1,1]])

# Extracted weights from scaled ACT model
w1_HA = np.array([-1578, -1578])
b1_HA = 2132

w1_HB = np.array([2059, 2064])
b1_HB = -1029

print("Expected integer-domain hidden values (Sigmoid):")
for x in X:
    # Node A
    zA = np.dot(x, w1_HA) + b1_HA
    aA = np.clip((zA + 1024) // 2, 0, 1024)
    
    # Node B
    zB = np.dot(x, w1_HB) + b1_HB
    aB = np.clip((zB + 1024) // 2, 0, 1024)
    
    print(f"input {x}: HA_out={aA}, HB_out={aB}")