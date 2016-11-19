# 인터페이스 ([Interface](http://caffe.berkeleyvision.org/tutorial/interfaces.html))
Caffe는 날마다 변하는 사용법, 연구 코드를 가진 인터페이싱과 신속 시제품화을 위해 커맨드 라인, Python, 그리고 Matlab 인터페이스를 가지고 있다. Caffe는 중심으로 C++ 라이브러리이며 개발을 위한 모듈식의 인터페이스를 노출시키는 반변에, 모든 때마다 관습적 모읍집(custom compilation)을 요청하지는 않는다. cmdcaffe, pycaffe, matcaffe 인터페이스가 당신을 위해 준비됬다.

## 1. 커맨드라인 (Command Line)
커맨드 라인 인터페이스 - cmdcaffe - 는 모델 트레이닝, 스코어링, 진단들을 위한 Caffe 도구이다. 한번 caffe를 어떠한 도움말 없이 실행시켜보라. 이 도구와 다른 것들은 caffe/build/tools안에서 찾을수 있다. (The following example calls require completing the LeNet / MNIST example first.)
* Training : "caffe train"은 저장된 스냅샷으로부터 학습을 재개하면서 스크래치로부터 모델과 새로운 데이터와 업무에 잘 조율된 모델을 학습한다.
 * 모든 트레이닝은 -solver solver.prototxt 인수를 통해 solver 구성이 요구된다.
 * 재개하는 것은 해결사 스냅샷을 읽어올려면 -snapshot model_iter_1000.solverstate 인수가 요구된다.
 * 잘 조율시키기 위해서는 모델 초기화를 위해 -weights model.caffemodel가 요구된다.
예시로 다음을 실행시켜볼 수 있다.
```
# LeNet 트레이닝
caffe train -solver examples/mnist/lenet_solver.prototxt
# GPU 2 상에서 트레이닝
caffe train -solver examples/mnist/lenet_solver.prototxt -gpu 2
# 중간지점 스냅샷으로부터 트레이닝 재개
caffe train -solver examples/mnist/lenet_solver.prototxt -snapshot examples/mnist/lenet_iter_5000.solverstate
```
잘 조율시키는 것에 대한 예시는 "examples/finetuning_on_flickr_style"을 보라, 하지만 트레이닝은 다음 한줄로 호출한다.
```
# 스타일을 알아보기위한 잘 조율된 CaffeNet 모델 가중치
caffe train -solver examples/finetuning_on_flickr_style/solver.prototxt -weights models/bvlc_reference_caffenet/bvlc_reference_caffenet.caffemodel
```      

* Testing : "caffe test"는 테스트 단꼐에서 그들을 가동시킴에 의해 모델을 점수매긴다. 그의 스코어로 망 출력을 보고한다. 망 설계는 정확도 측정이나 출력으로써 손실을 정의해야만 한다. 단위 처리량 점수는 보고된 뒤에 공정의 전체평균이 기록된다.
```
# 모델 구조 "lenet_train_test.prototxt"에서 정의된 것처럼 유효성 세트상에 훈련된 LeNet model가 점수 매겨진다.
caffe test -model examples/mnist/lenet_train_test.prototxt -weights examples/mnist/lenet_iter_10000.caffemodel -gpu 0 -iterations 100
```
* Benchmarking: "caffe time"은 타이밍과 동일화를 통해 계층간 계층의 모델 실행을 밴치마킹한다. 이것은 시스템 수행을 체크하고 모델을 대한 상대적 실행 시간을 측정하는데 유용하다.
```
# (These example calls require you complete the LeNet / MNIST example first.)
# 10번 반복을 위한 CPU 상의 LeNet 트레이닝 시간을 측정 
caffe time -model examples/mnist/lenet_train_test.prototxt -iterations 10
# 디폴트 50 반복을 위한 GPU상의 LeNet 트레이닝 시간을 측정
caffe time -model examples/mnist/lenet_train_test.prototxt -gpu 0
# 10번 반복에 대한 첫 GPU 상에서 주어지는 가중치로 구성된 모델 설계 시간을 측정
time a model architecture with the given weights on the first GPU for 10 iterations
caffe time -model examples/mnist/lenet_train_test.prototxt -weights examples/mnist/lenet_iter_10000.caffemodel -gpu 0 -iterations 10
```
* Diagnostics: "caffe device_query"은 언급에 대한 GPU 디테일과 다중 GPU 기계에서 주어진 장치상에서 실행하기 위한 장치 순서를 체크하는 것을 보고한다.
```
# 첫번 재 장치에 대하여 물어본다.
caffe device_query -gpu 0
```
* Parallelism: "-gpu"는 다중 GPU 상에서 돌아가는 ID들의 리스트를 컴마로 나눌수 있는 Caffe 도구이다. 해결사와 망은 각각의 GPU에 대하여 인스턴스화되어지고, 일회 처리량의 크기는 효율적으로 GPU의 수에 의하여 곱해진다.단일 GPU 트레이닝을 재생산하기 위해서는 네트워크 정의에 맞추어 일회 처리량 사이즈를 줄여야 한다.

# It didn't saved. it is in progress