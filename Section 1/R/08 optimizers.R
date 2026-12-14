# Why?
library(torch)
l <- nn_linear(10, 2)
opt <- optim_sgd(l$parameters, lr = 0.1)
adam <- optim_adam(l$parameters, lr = 0.1)
