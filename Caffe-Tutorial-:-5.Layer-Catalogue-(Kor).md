# 계층 ([Layers](http://caffe.berkeleyvision.org/tutorial/layers.html))
Caffe 모델을 생성하기 위해, Protocol Buffer Definition file (prototext)에서 모델의 설계를 정의해야할 필요가 있다.
Caffe 계층들과 그들의 파라미터는 [caffe.proto](https://github.com/BVLC/caffe/blob/master/src/caffe/proto/caffe.proto)에 프로젝트를 위한 protocol buffer definitions에 정의되어 있다.

## 1. 시각 계층 (Vision Layers)
* Header : ./include/caffe/vision_layers.hpp   

시각 계층들은 보통 입력으로써 이미지를 취하고 출력으로써 다른 이미지를 생산한다. 현실세계에서 전형적인 "이미지"는 아마 흑백 이미지로써 단일 색 채널 (c=1) 이나, RGB (red, green, blue) 이미지로써 세개의 색 채널 (c = 3)을 가진다. 하지만 이 글 맥락에서, 이미지의 특성을 구별하는 것은 이미지의 공간적 구조이다. : 보통 이미지는 약간의 사소하지 않은 높이 h>1 그리고 너비 w>1를 가진다. 이러한 2D 기하학 구조는 자연스럽게 그자체를 입력을 어떻게 처리할지에 대한 확실한 결정을 내린다. 실제로 대부분의 시각 계층들은 출력의 지역과 일치하는 것을 생산하기 위해 입력의 몇몇 지역에 특정한 작용을 적용시킴에 의해 활동한다. 반대로, 다른 계층들은 (몇몇의 예외를 포함해) 입력의 공간적 구조를 무시한다. 이는 효율적으로 chw 차원에 "하나의 큰 벡터" 로써 그것을 다루기 때문이다.

### Convolution
* Layer type: Convolution
* CPU implementation: ./src/caffe/layers/convolution_layer.cpp
* CUDA GPU implementation: ./src/caffe/layers/convolution_layer.cu
* Parameters (ConvolutionParameter convolution_param)
 * 요구사항.
  * num_output (c_o): the number of filters
  * kernel_size (or kernel_h and kernel_w): 각 필터의 너비와 높이를 명시한다.
 * 강력한 권고사항.
  * weight_filler [default type: 'constant' value: 0]
 * 추가 옵션.
  1. bias_term [default true]: 필터 출력에 추가적인 편향의 집단을 적용할 것인지 학습시킬 것인지 명시한다.
  2. pad (or pad_h and pad_w) [default 0]: (암묵적으로) 입력의 각각 사이드에 추가할 픽셀의 수를 명시한다.
  3. stride (or stride_h and stride_w) [default 1]: 출력에 필터를 적용할 간격들 위치을 명시한다
  4. group (g) [default 1]: 만약 g>1 면, 입력의 부분 집합에 각각 필터의 연결을 제한한다. 특히 입력과 출력 채널이 g 그룹들로 나누어지고, i번째 출력 그룹 채널은 오직 i번째 입력 그룹 채널과 연결될 것이다.
* Input
 * n * c_i * h_i * w_i
* Output
 * n * c_o * h_o * w_o, where h_o = (h_i + 2 * pad_h - kernel_h) / stride_h + 1 and w_o likewise.
* Sample (as seen in ./models/bvlc_reference_caffenet/train_val.prototxt)
```
layer {
  name: "conv1"
  type: "Convolution"
  bottom: "data"
  top: "conv1"
  # learning rate and decay multipliers for the filters
  param { lr_mult: 1 decay_mult: 1 }
  # learning rate and decay multipliers for the biases
  param { lr_mult: 2 decay_mult: 0 }
  convolution_param {
    num_output: 96     # learn 96 filters
    kernel_size: 11    # each filter is 11x11
    stride: 4          # step 4 pixels between each filter application
    weight_filler {
      type: "gaussian" # initialize the filters from a Gaussian
      std: 0.01        # distribution with stdev 0.01 (default mean: 0)
    }
    bias_filler {
      type: "constant" # initialize the biases to zero (0)
      value: 0
    }
  }
}
```
컨볼루션 계층은 출력이미지에서 각각 하나의 특징 맵을 생산하면서 배울수 있는 필터들의 집단으로 입력 이미지를 감아놓는다.

### Pooling
* Layer type: Pooling
* CPU implementation: ./src/caffe/layers/pooling_layer.cpp
* CUDA GPU implementation: ./src/caffe/layers/pooling_layer.cu
* Parameters (PoolingParameter pooling_param)
 * 요구 사항
 * kernel_size (or kernel_h and kernel_w): 각각의 필터의 높이와 너비를 명시한다.
 * 추가 사항
 * pool [default MAX]: pooling 메소드. 현재의 MAX, AVE나 STOHASTIC 명시
 * pad (or pad_h and pad_w) [default 0]: (암묵적으로) 입력의 각 사이드에 추가할 픽셀수를 명시한다.
 * stride (or stride_h and stride_w) [default 1]: 입력에 필터를 적용할 간격을 명시한다.
* Input
 * n * c * h_i * w_i
* Output
 * n * c * h_o * w_o, where h_o and w_o are computed in the same way as convolution.
* Sample (as seen in ./models/bvlc_reference_caffenet/train_val.prototxt)
```
layer {
  name: "pool1"
  type: "Pooling"
  bottom: "conv1"
  top: "pool1"
  pooling_param {
    pool: MAX
    kernel_size: 3 # pool over a 3x3 region
    stride: 2      # step two pixels (in the bottom blob) between pooling regions
  }
}
```

### Local Response Normalization (LRN)
* Layer type: LRN
* CPU Implementation: ./src/caffe/layers/lrn_layer.cpp
* CUDA GPU Implementation: ./src/caffe/layers/lrn_layer.cu
* Parameters (LRNParameter lrn_param)
 * 추가 사항
 * local_size [default 5]: (LRN 채널안에 대하여) 모두 더할 사각형 지역의 사이드 길이나 (cross channel LRN에 대하여) 모두 더할 채널의 수
 * alpha [default 1]: 파라미터 크기 설정 (아래 참고)
 * beta [default 5]: 지수 (아래 참고)
 * norm_region [default ACROSS_CHANNELS]: (WITHIN_CHANNEL) 공간적 위치 근처와 (ACROSS_CHANNELS) 인접한 채널중 어떤 것을 모두 더할지

공간 반응 표준화 계층은 로컬 입력 지역 전체를 표준화 함에 의해 "측면 억제"의 한 종류를 수행한다. ACROSS_CHANNELS 모드에서, 로컬 지역은 근처 채널들을 넘어 확장되지만, 공간적 확장은 없다. (예를들면 local_size x 1 x 1 같이 모양을 가질뿐이다.) WITHIN_CHANNEL에서는, 로컬 지역이 공간적으로 확장되지만, 분리된 채널들에서는 그렇지 못한다. (예를들어 그들은 1 x local_size x local_size와 같은 모양을 가질 뿐이다.) 각각의 입력값은 (1+(α/n)∑ix2i)β에 의해 나누어 지며, 여기서 n은 각각 로컬 지역의 크기이며, 합은 그 값으로 중심이 된 지역에 의해 점유된다. (zero padding이 필요한 곳에 추가된다.)

### im2col
im2col은 몰라도 되는 것을 이미지에서 열로 바뀌는 것을 도와준다.
Im2col is a helper for doing the image-to-column transformation that you most likely do not need to know about. This is used in Caffe’s original convolution to do matrix multiplication by laying out all patches into a matrix.