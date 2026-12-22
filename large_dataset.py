import torch as t
import torch.nn as nn
import numpy as np
import plotly.graph_objects as go
import time



mse = nn.MSELoss()#the loss function (x-p)**2

t.manual_seed(0)

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        #a simple MLP with one input,1 hidden layer with 2 neurons,1 output
        self.h1 = nn.Linear(1,2)
        self.out = nn.Linear(2,1)

    def forward(self,x):
        x = t.relu(self.h1(x))#will use relu on the hidden layer Z
        x = self.out(x)
        return x

x = t.linspace(-2,2,100000).unsqueeze(1)

y = x**2

model = Network()

optimiser = t.optim.SGD(model.parameters(),lr = 0.02)

epoch = 20000

start = time.perf_counter() #start the counter 

for i in range(epoch):

    optimiser.zero_grad()
    loss = mse(model(x),y)
    loss.backward()
    optimiser.step()
    
total_time_torch_largedataMLP = time.perf_counter() - start #total time elapsed since i made the "start" variable


#the same neural network (with different weight and bias) than the upper one but this one is made from scratch :

def relu(z):
    # keep positive numbers, put 0 if negative
    return np.maximum(0, z)

def relu_derivative(z):
    # the slope is 1 if z > 0, otherwise 0
    return (z > 0).astype(float)

def initialize(n_hidden, seed):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.standard_normal((1, n_hidden)),
        "b1": rng.standard_normal((1, n_hidden)),
        "W2": rng.standard_normal((n_hidden, 1)),
        "b2": np.zeros((1, 1)),
    }

def forward(X, params):
    z1 = X @ params["W1"] + params["b1"]
    a1 = relu(z1)
    y_pred = a1 @ params["W2"] + params["b2"]  # no activation on the output

    return z1, a1, y_pred

def backward(X, y, z1, a1, y_pred, params):
    # compute the gradients for the loss
    delta2 = (2 / len(X)) * (y_pred - y)
    delta1 = (delta2 @ params["W2"].T) * relu_derivative(z1)

    return {
        "W1": X.T @ delta1,
        "b1": delta1.sum(axis=0, keepdims=True),
        "W2": a1.T @ delta2,
        "b2": delta2.sum(axis=0, keepdims=True),
    }

def train(X, y, n_hidden=2, learning_rate=0.02, epochs=20000, seed=0):
    params = initialize(n_hidden, seed)

    for epoch in range(epochs + 1):
        z1, a1, y_pred = forward(X, params)
        gradients = backward(X, y, z1, a1, y_pred, params)

        for name in params:
            params[name] -= learning_rate * gradients[name]

    return params


if __name__ == "__main__":

    X = np.linspace(-2, 2, 100000).reshape(-1, 1)  # 100000 points from -2 to 2
    y = X ** 2

    start_timer_numpy = time.perf_counter()
    
    params = train(X, y)

    total_time_numpy_largedataMLP = time.perf_counter() - start_timer_numpy
    y_pred = forward(X, params)[2]






#this is the code that make the diagram 

x_bar = ["numpy MLP (from scratch)",  "pytorch MLP"]
y_bar = [total_time_numpy_largedataMLP,total_time_torch_largedataMLP]

y_bar_rounded = [round(x,2) for x in y_bar]

graph = go.Figure(
    go.Bar(
        x =x_bar,
        y = y_bar,
        text= y_bar_rounded,
        textposition="outside",
        marker_color ="#995C00"
    )
)

graph.update_layout(
    title = "Training Time Comparison: Same MLP in Two Implementations (with the same big dataset)",
    yaxis_title = "time (sec)",
    xaxis_title = "type of code used to create the same MLP"
)

graph.show(renderer = "browser")
