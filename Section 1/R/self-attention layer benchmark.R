library(torch)

# 1. Define a basic Multi-Head Self-Attention layer from scratch
self_attention <- nn_module(
  "SelfAttention",
  initialize = function(embed_dim, num_heads) {
    self$embed_dim <- embed_dim
    self$num_heads <- num_heads
    self$head_dim <- embed_dim %/% num_heads

    # Single linear projection for Query, Key, and Value
    self$qkv_proj <- nn_linear(embed_dim, 3 * embed_dim, bias = FALSE)
    self$out_proj <- nn_linear(embed_dim, embed_dim)
  },
  forward = function(x) {
    # x shape: [batch_size, seq_len, embed_dim]
    B <- x$size(1)
    T <- x$size(2)
    C <- x$size(3)

    # Project and split into Q, K, V -> each [B, num_heads, T, head_dim]
    qkv <- self$qkv_proj(x)$view(c(B, T, 3, self$num_heads, self$head_dim))
    q <- qkv[,, 1, , ]$transpose(2, 3)
    k <- qkv[,, 2, , ]$transpose(2, 3)
    v <- qkv[,, 3, , ]$transpose(2, 3)

    # Scaled Dot-Product Attention: Softmax(Q @ K^T / sqrt(d_k)) @ V
    # scale <- sqrt(self$head_dim)
    # scores <- torch_matmul(q, k$transpose(-2, -1)) / scale
    # attn_weights <- nnf_softmax(scores, dim = -1)
    # out <- torch_matmul(attn_weights, v)

    # Replace the manual scores / softmax / matmul lines with:
    out <- torch_scaled_dot_product_attention(q, k, v)

    # Recombine heads -> [B, T, embed_dim]
    out <- out$transpose(2, 3)$contiguous()$view(c(B, T, C))
    self$out_proj(out)
  }
)

# 2. Benchmark helper function
benchmark_device <- function(
  device_name,
  batch_size = 32,
  seq_len = 256,
  embed_dim = 512,
  num_heads = 8,
  n_iters = 50
) {
  dev <- torch_device(device_name)

  # Move model and synthetic input batch to the target device
  model <- self_attention(embed_dim, num_heads)$to(device = dev)
  x <- torch_randn(batch_size, seq_len, embed_dim, device = dev)

  # Warm-up passes (initializes CUDA kernels & memory allocator)
  for (i in 1:5) {
    out <- model(x)
    loss <- out$sum()
    loss$backward()
    model$zero_grad()
  }
  if (device_name == "cuda") {
    cuda_synchronize()
  }

  # Timed loop (forward + backward pass)
  t_start <- proc.time()[["elapsed"]]
  for (i in 1:n_iters) {
    out <- model(x)
    loss <- out$sum()
    loss$backward()
    model$zero_grad()
  }
  # Crucial: wait for asynchronous GPU operations to finish before stopping clock
  if (device_name == "cuda") {
    cuda_synchronize()
  }
  elapsed <- proc.time()[["elapsed"]] - t_start

  cat(sprintf(
    "%-5s | %d iters: %.3f sec (%.2f ms / iter)\n",
    toupper(device_name),
    n_iters,
    elapsed,
    (elapsed / n_iters) * 1000
  ))
  invisible(elapsed)
}

# 3. Run the comparison
cat("Running Self-Attention Benchmark (Batch=32, SeqLen=256, Dim=512)...\n\n")
t_cpu <- benchmark_device("cpu")

if (cuda_is_available()) {
  t_gpu <- benchmark_device("cuda")
  cat(sprintf("\nSpeedup on GTX 1650: %.1fx faster than CPU\n", t_cpu / t_gpu))
} else {
  cat("CUDA not available.\n")
}
