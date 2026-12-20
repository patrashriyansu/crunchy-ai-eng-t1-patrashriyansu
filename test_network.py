import numpy as np
from network import Network, gradient_check


def test_hand_calculation():
    net=Network((2,2,1))
    net.weights=[np.array([[1.,-1.],[2.,1.]]),np.array([[2.],[3.]])]
    net.biases=[np.zeros((1,2)),np.zeros((1,1))]
    # [1,2] -> [5,1] -> 13, [2,0] -> [2,0] -> 4
    np.testing.assert_allclose(net.forward(np.array([[1.,2.],[2.,0.]]))[0],[[13.],[4.]])


def test_gradient():
    net=Network()
    result=gradient_check(net,np.ones((4,8))*.13,np.ones((4,1)))
    assert result["max_absolute_error"] < 1e-6
