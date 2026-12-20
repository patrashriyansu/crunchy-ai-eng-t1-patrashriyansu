# One layer of backpropagation

Let a batch of inputs be X with shape (B, d), weights W with shape (d, h), and bias b with shape (1, h). The layer computes Z = XW + b and A = max(0, Z).

Suppose G is the derivative of the scalar loss with respect to A. The chain rule gives D = G ⊙ 1[Z > 0]. Each element of Z depends linearly on its input row, so the weight derivative is XᵀD. The bias is shared across rows, so its derivative is the row sum of D. The derivative passed to the previous layer is DWᵀ.

For the final linear output and mean squared error, the starting derivative is 2(prediction − target) divided by the number of output elements. We update each parameter by subtracting the learning rate times its derivative. At zero, this implementation chooses a ReLU derivative of zero. Finite differences test the implementation away from the kink.
