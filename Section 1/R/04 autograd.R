# Autograd in torch
library(torch)

x1 <- torch_tensor(2, requires_grad = TRUE)
x2 <- torch_tensor(2, requires_grad = TRUE)
# The value of 2 for both tensors was chosen completely arbitrarily

x3 <- x1$square()
x5 <- x3 * 0.2

x4 <- x2$square()
x6 <- x4 * 0.2

x7 <- x5 + x6 - 5
x7$requires_grad # TRUE

x7$backward()
x1$grad
x2$grad

x3$grad
x3$grad_fn

library(ggplot2)
loss_fn <- function(x1, x2) 0.2 * x1^2 + 0.2 * x2^2 - 5
grid <- expand.grid(
  w1 = seq(-2, 2, length.out = 200),
  w2 = seq(-2, 2, length.out = 200)
)

grid$loss <- loss_fn(grid$w1, grid$w2)

ggplot(grid, aes(x = w1, y = w2, fill = loss)) +
  geom_raster() +
  scale_fill_viridis_c(option = "magma", direction = -1) +
  labs(
    title = "2D Loss Surface",
    x = "w1",
    y = "w2",
    fill = "Loss"
  ) +
  theme_minimal()

ggplot(grid, aes(x = w1, y = w2, z = loss)) +
  stat_summary_hex(fun = mean, bins = 35) +
  scale_fill_viridis_c(option = "magma", direction = -1) +
  labs(
    title = "2D Loss Surface",
    x = "w1",
    y = "w2",
    fill = "Loss"
  ) +
  theme_bw(base_family = "serif") +
  theme(
    panel.grid = element_blank(),
    panel.border = element_rect(colour = "black", fill = NA, linewidth = 0.8),
    axis.text = element_text(colour = "black"),
    axis.ticks = element_line(colour = "black", linewidth = 0.5),
    axis.ticks.length = unit(-0.15, "cm"), # Inward-pointing ticks
    plot.title = element_text(hjust = 0.5, margin = margin(b = 10)),
    legend.title = element_text(margin = margin(b = 6))
  )
