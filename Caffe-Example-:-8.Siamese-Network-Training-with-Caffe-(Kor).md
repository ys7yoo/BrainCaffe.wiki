# Caffe를 이용한 샴 네트워크 학습하기 [(Siamese Network Training with Caffe)](http://caffe.berkeleyvision.org/gathered/examples/siamese.html)

이 예시는 Caffe에서 샴 네트워크를 사용하여 모델을 학습하기위해 우리가 가중치 공유와 대조하는 손실함수을 어떻게 사용할 수 있는지를 보여준다.

우리는 Caffe를 성공적으로 컴파일 했다고 가정할 것이다. 아니라면, [설치페이지](http://caffe.berkeleyvision.org/installation.html)ㄹ를 참고하길 바란다. 이 예시는 [MNIST 입문서](https://github.com/ys7yoo/BrainCaffe/wiki/Caffe-Example-:-2.Training-LeNet-on-MNIST-with-Caffe-(Kor))을 기반으로 구축한다. 그래서 계속하기전에, 이걸 먼저 읽고 오는게 좋을것이다.

이 가이드는 모든 경로들을 명시하고 모든 명령어들은 Caffe root 디렉토리에서 실행되어진다고 가정한다.

## 데이터세트 준비하기(Prepare Datasets)
당신은 처음에 MNIST 웹사이트에서 데이터를 다운로드받고 전환할 필요가 있다. 이를위해서는, 간단히 다음과 같은 명령어를 실행하라:
```
./data/mnist/get_mnist.sh
./examples/siamese/create_mnist_siamese.sh
```
이 명령어를 실행한후 두개의 데이터세트 ./examples/siamese/mnist_siamese_train_leveldb와 ./examples/siamese/mnist_siamese_test_leveldb가 있을 것이다.

## 모델(The Model)
처음에, 우리는 샴 네트워크를사용해 학습하기를 원하는 모델을 정의할 것이다. 우리는 ./examples/siamese/mnist_siamese.prototxt에 정의된 컨볼루션 망을 사용할 것이다. 이 모델은 거의 정확하게 LeNet 모델과 일치하는데, 오직 한가지 다른점은 2차원 벡터를 생성하는 선형 "특징" 계층으로 10개의 숫자 클래스 이상의 가능성을 생산하는 상위 계층을 대체해온것이다.
```
layer {
  name: "feat"
  type: "InnerProduct"
  bottom: "ip2"
  top: "feat"
  param {
    name: "feat_w"
    lr_mult: 1
  }
  param {
    name: "feat_b"
    lr_mult: 2
  }
  inner_product_param {
    num_output: 2
  }
}
```

 wip