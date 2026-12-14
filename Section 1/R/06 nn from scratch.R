library(torch)
x <- torch_randn(100, 3)
w <- torch_randn(3, 1, requires_grad = TRUE)
b <- torch_zeros(1, 1, requires_grad = TRUE)

y <- x$matmul(w) + b

# Now with a hidden-layer
w1 <- torch_randn(3, 8, requires_grad = TRUE)
b1 <- torch_zeros(1, 8, requires_grad = TRUE)

w2 <- torch_randn(8, 1, requires_grad = TRUE)
b2 <- torch_zeros(1, 1, requires_grad = TRUE)

# Generate random data
d_in <- 3
n <- 100
x <- torch_randn(n, d_in)
coefs <- c(0.2, -1.3, -0.5)
y <- x$matmul(coefs)$unsqueeze(2) + torch_randn(n, 1)

# Build the network
d_hidden <- 32
d_out <- 1
w1 <- torch_randn(d_in, d_hidden, requires_grad = TRUE)
w2 <- torch_randn(d_hidden, d_out, requires_grad = TRUE)
b1 <- torch_zeros(1, d_hidden, requires_grad = TRUE)
b2 <- torch_zeros(1, d_out, requires_grad = TRUE)

# Train the network
learning_rate <- 1e-3

for (t in 1:200) {
  y_pred <- x$mm(w1)$add(b1)$relu()$mm(w2)$add(b2)

  loss <- (y_pred - y)$pow(2)$mean()
  if (t %% 10 == 0) {
    cat("Epoch: ", t, "   Loss: ", loss$item(), "\n")
  }

  loss$backward()

  with_no_grad({
    w1 <- w1$sub_(learning_rate * w1$grad)
    w2 <- w2$sub_(learning_rate * w2$grad)
    b1 <- b1$sub_(learning_rate * b1$grad)
    b2 <- b2$sub_(learning_rate * b2$grad)

    w1$grad$zero_()
    w2$grad$zero_()
    b1$grad$zero_()
    b2$grad$zero_()
  })
}
