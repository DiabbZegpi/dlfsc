library(torch)
# binary data
target <- torch_tensor(c(1, 0, 0, 1, 1))
unnormalized_estimate <- torch_tensor(c(3, 2.7, -1.2, 7.7, 1.9))
probability_estimate <- nnf_sigmoid(unnormalized_estimate)
probability_estimate

nnf_binary_cross_entropy_with_logits(unnormalized_estimate, target)
nnf_binary_cross_entropy(probability_estimate, target)

# Multiclass data
target <- torch_tensor(c(2, 1, 3, 1, 3), dtype = torch_long())
unnormalized_estimate <- torch_tensor(rbind(
  c(1.2, 7.7, -1),
  c(1.2, -2.1, -1),
  c(0.2, -0.7, 2.5),
  c(0, -0.3, -1),
  c(1.2, 0.1, 3.2)
))

probability_estimate <- nnf_softmax(unnormalized_estimate, dim = 2)
probability_estimate
logprob_estimate <- nnf_log_softmax(unnormalized_estimate, dim = 2)
logprob_estimate
nnf_cross_entropy(unnormalized_estimate, target)
nnf_nll_loss(logprob_estimate, target)

# binary data, multiclass method
target <- torch_tensor(c(1, 0, 0, 1, 1))
unnormalized_estimate <- torch_tensor(c(3, 2.7, -1.2, 7.7, 1.9))
probability_estimate <- nnf_sigmoid(unnormalized_estimate)
nnf_binary_cross_entropy(probability_estimate, target)

mat <- probability_estimate |> as.matrix()
multiclass_probability <- torch_tensor(cbind(1 - mat, mat))
target <- target + 1
nnf_nll_loss(torch_log(multiclass_probability), target$to(dtype = torch_long()))
