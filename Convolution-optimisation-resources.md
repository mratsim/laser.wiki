Convolutions are probably the most used operations in both deep learning and image processing. With the rise of convolutions for sound processing, NLP and time-series, it is also critical there.

In image processing, convolutions are at the heart of blur, sharpen, emboss, edge detection and much more functions as well.

## What is it

We use the deep learning terminology instead of the signal/image processing terminology.

A convolution does the following (image courtesy of [Theano doc](http://deeplearning.net/software/theano/tutorial/conv_arithmetic.html)):

![Convolution](http://deeplearning.net/software/theano/_images/numerical_no_padding_no_strides.gif)

Input in blue, result in green, and convolution kernel or filter:

![filter](http://deeplearning.net/software/theano/_images/math/d7acc4aeb74d9e9cb5fb51482a302196594837fe.png)

We slide the filter and a dot product between it and the input gives an element of the result.

### Convolution vs cross-correlation
⚠ In signal-processing this "sliding dot-product" operation is called cross-correlation. From [Udacity](https://www.youtube.com/watch?v=C3EEy8adxvc)

![Convolution vs cross-correlation](https://gist.github.com/mratsim/e3d252f91b62862d04a69c4f91abc753/raw/0162fc99c53b888f2d0e188e8c2dca431918ff13/conv_vs_crosscor.png)

From the equation in the image a cross-correlation is just a flipped convolution:
```
Cross-correlation      Convolution
     a b c               i h g      
     d e f               f e d
     g h i               c b a   
```
For deep learning since the filter is initialised at random it doesn't matter.
Cross-correlation is simpler as iteration is done in a natural way however for signal processing,
convolution has the nice property of being commutative in the Fourier domain, meaning that you can
precompute and fuse convolution kernels before applying them.

We will use convolution for the rest of this document.

## Computational complexity

A naive convolution of a matrix MxN with a filter k<sub>1</sub>xk<sub>2</sub> has a computational complexity of
O(MNk<sub>1</sub>k<sub>2</sub>) with data requirements of O(MN). So theoretically like GEMM (matrix multiplication also called dense, linear or affine layer) and unlike many other
deep learning operations, convolutions are compute-bound and not memory-bound.

See [roofline model](http://crd.lbl.gov/departments/computer-science/PAR/research/roofline/introduction/)
http://crd.lbl.gov/assets/Uploads/FTG/Projects/Roofline/_resampled/ResizedImage600300-rooflineai.png

Concretely that means that by using register blocking and cache blocking techniques to keep data in CPU cache we can seriously improve CPU performance similar compared to a naive implementation.

## Overview of convolution techniques

### Direct convolution

## x86 implementations

## Cuda implementations

## ARM implementations