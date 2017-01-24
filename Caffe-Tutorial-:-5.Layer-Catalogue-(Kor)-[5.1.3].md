# HDF5입력[(HDF5 Input)](http://caffe.berkeleyvision.org/tutorial/layers/hdf5data.html)
* 계층 타입: HDF5Data
* [Doxygen 자료](http://caffe.berkeleyvision.org/doxygen/classcaffe_1_1ImageDataLayer.html)
* 헤더: ./include/caffe/layers/hdf5_data_layer.hpp
* CPU 구현: ./src/caffe/layers/hdf5_data_layer.cpp
* CUDA GPU 구현: ./src/caffe/layers/hdf5_data_layer.cu

## 파라미터(Parameters)
* 파라미터 (HDF5DataParameter hdf5_data_param)
* ./src/caffe/proto/caffe.proto에서는:
```
// HDF5DataLayer로 사용된 파라미터를 저장한 메세지
message HDF5DataParameter {
  // 데이터 소스 명시.
  optional string source = 1;
  // 일회 처리량 명시.
  optional uint32 batch_size = 2;

  // 어느 데이터를 셔플할 지 명시.
  // 만약 shuffle == true면 the ordering of the HDF5 파일의 순서는 섞여지고,
  // 어느 주어진 HDF5파일속에 있는 데이터 순서도 섞여진다.
  // 하지만 다양한 파일들 사이에서 데이터는 끼워지지않는다; (임의의 순서로 )다른 파일상으로 이동되기전에
  // 모든 파일들의 데이터는 출력이다.
  optional bool shuffle = 3 [default = false];
}
```
###### [본문으로 돌아가기](https://github.com/ys7yoo/BrainCaffe/wiki/Caffe-Tutorial-:-5.Layer-Catalogue-(Kor))