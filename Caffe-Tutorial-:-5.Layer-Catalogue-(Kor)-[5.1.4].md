# HDF5 출력 계층[(HDF5 Output Layer)](http://caffe.berkeleyvision.org/tutorial/layers/hdf5output.html)
* 계층 타입: HDF5Output
* [Doxygen 자료](http://caffe.berkeleyvision.org/doxygen/classcaffe_1_1ImageDataLayer.html)
* 헤더: ./include/caffe/layers/hdf5_output_layer.hpp
* CPU 구현: ./src/caffe/layers/hdf5_output_layer.cpp
* CUDA GPU 구현: ./src/caffe/layers/hdf5_output_layer.cu

HDF5 출력 계층은 이 섹션에서 다른 계층의 반대되는 함수를 수행하는데 이는 디스크에 입력 blob를 작성한다.

## 파라미터(Parameters)
* 파라미터 (HDF5OutputParameter hdf5_output_param)
 * 요구 사항
   * file_name: 기록 할 위치의 파일 이름
* ./src/caffe/proto/caffe.proto에서는:
```
message HDF5OutputParameter {
  optional string file_name = 1;
}
```
###### [본문으로 돌아가기](https://github.com/ys7yoo/BrainCaffe/wiki/Caffe-Tutorial-:-5.Layer-Catalogue-(Kor))