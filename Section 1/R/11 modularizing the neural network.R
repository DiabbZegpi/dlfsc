library(torch)
d_in <- 3
n <- 100
x <- torch_randn(n, d_in)
coefs <- c(0.2, -1.3, -0.5)
y <- x$matmul(coefs)$unsqueeze(2) + torch_randn(n, 1)

# Network
d_hidden <- 32
d_out <- 1
nnet <- nn_sequential(
  nn_linear(d_in, d_hidden),
  nn_relu(),
  nn_linear(d_hidden, d_out)
)

opt <- optim_adam(nnet$parameters)

for (t in 1:200) {
  # Forward pass
  y_pred <- nnet(x)

  # Compute loss
  loss <- nnf_mse_loss(y_pred, y)
  if (t %% 10 == 0) {
    cat("Epoch: ", t, "   Loss: ", loss$item(), "\n")
  }

  # Backpropagation
  opt$zero_grad()
  loss$backward()

  # Update weights
  opt$step()
}
