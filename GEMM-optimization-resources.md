TODO: very WIP

## Challenges

1. There is no batched GEMM in OpenBLAS
2. BLIS and cublas strided GEMM supports arbitrary strides which avoids a copy to a contiguous tensor.
   but neither MKL or OpenBLAS supports it. Arbitrary strides are resolved during packing.
3. In deep learning, GEMMs and convolutions (which often use GEMM) are always followed by a non-linear activation which is memory-bound. Allowing non-linearity + GEMM fusion would probably increase throughput tremendously.

## Links

- https://www.codeproject.com/Articles/1169319/Reducing-Packing-Overhead-in-Matrix-Matrix-Multipl
- https://www.icl.utk.edu/files/publications/2017/icl-utk-1032-2017.pdf
- https://devblogs.nvidia.com/cutlass-linear-algebra-cuda/