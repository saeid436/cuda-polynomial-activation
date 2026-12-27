import unittest
import torch
from polyact import activation, cuda_forward, eager


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestActivation(unittest.TestCase):
    def test_shapes_and_dtypes(self):
        for dtype in (torch.float32, torch.float64):
            for shape in [(0,), (), (1,), (3,), (4,), (5,), (65,), (33, 19)]:
                x = torch.randn(shape, device="cuda", dtype=dtype)
                variants = ["baseline", "scalar"] + (
                    ["vector4"] if dtype == torch.float32 else [])
                for v in variants:
                    with self.subTest(dtype=dtype, shape=shape, variant=v):
                        torch.testing.assert_close(cuda_forward(x, v, 64, 1), eager(x))

    def test_misaligned_contiguous(self):
        x = torch.randn(1028, device="cuda")[1:]
        self.assertTrue(x.is_contiguous())
        self.assertNotEqual(x.data_ptr() % 16, 0)
        torch.testing.assert_close(cuda_forward(x, "vector4"), eager(x))

    def test_launch_settings(self):
        x = torch.randn(10003, device="cuda")
        for t in (64, 128, 256, 512, 1024):
            for cap in (0, 1, 32):
                for v in ("baseline", "scalar", "vector4"):
                    torch.testing.assert_close(cuda_forward(x, v, t, cap), eager(x))

    def test_nondefault_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x = torch.randn(10003, device="cuda")
            y = cuda_forward(x, "scalar")
            torch.testing.assert_close(y, eager(x))
        stream.synchronize()

    def test_invalid_inputs(self):
        for x in (torch.ones(2), torch.ones(2, device="cuda", dtype=torch.int32),
                  torch.ones(3, 4, device="cuda").t()):
            with self.assertRaises(RuntimeError):
                cuda_forward(x)
        with self.assertRaises(RuntimeError):
            cuda_forward(torch.ones(2, device="cuda"), threads=33)
        with self.assertRaises(RuntimeError):
            cuda_forward(torch.ones(2, device="cuda", dtype=torch.float64), "vector4")

    def test_backward(self):
        x = torch.randn(11, device="cuda", dtype=torch.float64, requires_grad=True)
        for v in ("baseline", "scalar"):
            self.assertTrue(torch.autograd.gradcheck(lambda z: activation(z, v), (x,)))

    def test_vector_gradient(self):
        x = torch.randn(37, device="cuda", requires_grad=True)
        g = torch.randn_like(x)
        (actual,) = torch.autograd.grad(activation(x, "vector4"), x, g)
        torch.testing.assert_close(actual, g * (2*x + 1))


if __name__ == "__main__":
    unittest.main()
