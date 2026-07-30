import numpy as np

X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([[0], [1], [1], [0]])

def step(x):
    return (x > 0).astype(float)

def step_deriv(x):
    # Proxy gradient (Straight-Through Estimator)
    return np.ones_like(x)

def relu(x):
    return np.maximum(0, x)

def relu_deriv(x):
    return (x > 0).astype(float)

def sigmoid_approx(x):
    return np.clip((x + 1) / 2, 0, 1)

def sigmoid_approx_deriv(x):
    return np.where((x >= -1) & (x <= 1), 0.5, 0.0)

def train(activation, deriv, name, lr=0.1):
    print(f"\nTraining {name}...")
    
    for attempt in range(100):
        # Variance-scaled weight initialization
        w1 = np.random.randn(2, 2) * np.sqrt(2.0/2)
        b1 = np.zeros((1, 2))
        w2 = np.random.randn(2, 1) * np.sqrt(2.0/2)
        b2 = np.zeros((1, 1))
        
        for i in range(10000):
            # Forward pass
            z1 = np.dot(X, w1) + b1
            a1 = activation(z1)
            
            z2 = np.dot(a1, w2) + b2
            a2 = activation(z2)
            
            # Error calculation
            error = y - a2
            
            # Backward pass (Chain Rule)
            d2 = error * deriv(z2)
            w2 += lr * np.dot(a1.T, d2)
            b2 += lr * np.sum(d2, axis=0, keepdims=True)
            
            d1 = np.dot(d2, w2.T) * deriv(z1)
            w1 += lr * np.dot(X.T, d1)
            b1 += lr * np.sum(d1, axis=0, keepdims=True)
            
        predictions = (a2 > 0.5).astype(int)
        
        if np.array_equal(predictions, y):
            print(f"Convergence at attempt {attempt + 1}")
            print(f"Hidden layer weights:\n{w1}")
            print(f"Output layer weights:\n{w2}")
            print(f"Predictions: {predictions.T}")
            print(f"Hidden layer biases:\n{b1}")
            print(f"Output layer biases:\n{b2}")
            return w1, b1, w2, b2
            
    print(f"Failed to converge.")
    return None

train(step, step_deriv, "Step Function")
train(relu, relu_deriv, "ReLU", lr=0.01)
train(sigmoid_approx, sigmoid_approx_deriv, "Sigmoid Approximation")