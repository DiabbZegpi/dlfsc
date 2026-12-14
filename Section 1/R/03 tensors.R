library(torch)

# 1 Tensor values
t1 <- torch_tensor(1)
t1

t1$dtype
t1$device
t1$shape

# changing some of its properties
t2 <- t1$to(dtype = torch_int())
t2$dtype

t2 <- t1$to(device = "cuda")
t2$device

# change its shape
t3 <- t1$view(c(1, 1))
t3$shape

# 2 Creating tensors
torch_tensor(1:5, dtype = torch_float(), device = "cuda")

torch_tensor(matrix(1:9, ncol = 3))

torch_tensor(array(1:24, dim = c(4, 3, 2)))

torch_randn(3, 3)
torch_rand(3, 3)
torch_zeros(2, 5)
torch_ones(2, 2)
torch_eye(n = 5)
torch_diag(c(1, 2, 3))

torch_tensor(JohnsonJohnson)

library(dplyr)
glimpse(Orange)

torch_tensor(Orange)
f <- factor(c("a", "b", "c"), ordered = TRUE)
torch_tensor(f)

Orange |>
  mutate(Tree = as.numeric(Tree)) |>
  as.matrix() |>
  torch_tensor()

library(modeldata)

# data(okc) this doesn't work
torch_tensor(c(1, NA, 3))
torch_nanquantile(torch_tensor(c(1, NA, 3)), q = 0.5)

# Operations on tensors
t1 <- torch_tensor(c(1, 2))
t2 <- torch_tensor(c(3, 4))

torch_add(t1, t2)
t1$add(t2)
t1$add_(t2)
t1

t1 <- torch_tensor(1:3)
t2 <- torch_tensor(4:6)
t1$dot(t2)
t1$t()$dot(t2)
t1$dot(t2$t())

t3 <- torch_tensor(matrix(1:12, ncol = 3, byrow = TRUE))
t3$matmul(t1)

torch_multiply(t1, t2)
torch_multiply(t3, t1)

m <- outer(1:3, 1:6)
sum(m)
apply(m, 1, sum)
apply(m, 2, sum)

t <- torch_outer(torch_tensor(1:3), torch_tensor(1:6))
t$sum()
t$sum(dim = 1)
t$sum(dim = 2)

t <- torch_randn(4, 3, 2)
t$mean(dim = c(1, 2))
t$mean(dim = c(2))

# Indexing and slicing
t <- torch_tensor(matrix(1:9, ncol = 3, byrow = TRUE))
t[1, ]
t[1, , drop = FALSE]

t <- torch_rand(3, 3, 3)
t[1:2, 2:3, c(1, 3)]

t <- torch_tensor(matrix(1:4, ncol = 2, byrow = TRUE))
t[-1, -1]

t <- torch_tensor(matrix(1:20, ncol = 10, byrow = TRUE))
t[, 1:8:2]

t[1, .., drop = FALSE]
t <- torch_randn(2, 2, 2, 2)
t[1, ..]
t[1, .., 2, drop = FALSE]

# Reshaping
t <- torch_zeros(24)
t2 <- t$view(c(2, 12))
t$storage()$data_ptr()
t2$storage()$data_ptr()

t <- torch_tensor(matrix(1:15, nrow = 3, byrow = TRUE))
t$stride()
t2 <- t$view(c(5, 3))
t2$stride()

t3 <- t$t()
t$storage()$data_ptr()
t3$storage()$data_ptr()

t3$stride()

t <- torch_randn(3)
t$unsqueeze(2)

t <- torch_randn(3, 3)
t2 <- t$t()$reshape(9) # This gives an error
t$storage()$data_ptr()
t2$storage()$data_ptr()

# 6. Broadcasting
t1 <- torch_randn(3, 5)
t1 * 0.5

m <- matrix(1:15, ncol = 5, byrow = TRUE)
m2 <- matrix(1:5, ncol = 5, byrow = TRUE)
m + m2 # Error: non-conformable arrays

t <- torch_tensor(m)
t2 <- torch_tensor(m2)

t$shape
t2$shape

t$add(t2)
t3 <- torch_tensor(1:5)
t3$shape
t$add(t3)
