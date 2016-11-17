# 해결사 ([Solver](http://caffe.berkeleyvision.org/tutorial/solver.html))
해결사(solver)는 손실을 향상시키려는 시도를 하는 파라미터 업데이트를 형성하기위해 네트워크의 정방향 추측과 역방향 그래디언트를 조직함에 의해 모델 최적화를 조절한다. 학습의 필수 사항들은 최적화를 감독하고 파라미터 업데이트를 생성하기위한 해결사와 손실과 그래디언트를 산출하기위한 망 사이로 나뉘어진다.   
 Caffe의 해결사는 다음과 같다.
* Stochastic Gradient Descent ( type : "SGD" )
* AdaDelta ( type : "AdaDelta" )
* Adaptive Gradient (type: "AdaGrad"),
* Adam (type: "Adam"),
* Nesterov’s Accelerated Gradient (type: "Nesterov") and
* RMSprop (type: "RMSProp")
* The Caffe solvers are:

 해결사는
1. 최적화 부기 기록의 발판을 마련해주고 학습을 위한 훈련 네트워크와 평가를 위한 실험 네트워크를 생성해준다.
2. 반복적으로 정방향 / 역방향을 호출하고 파라미터를 업데이트함으로써 최적화를 진행한다.
3. (주기적으로) 실험 네트워크들을 평가한다.
4. 최적화 내내 모델과 해결사 상태의 스냅샷을 찍는다.

 각 반복마다 초기화부터 학습된 모델까지 모든 방법에 가중치를 취하기 위해
1. 손실과 출력을 계산하기위해 정방향 네트워크를 호출한다.
2. 그래디언트를 계산하기 위해 역방향 네트워크를 호출한다.
3. 해결사 메소드에 따라 파라미터 업데이트 속에 그래디언트가 포함된다.
4. 학습률, 기록, 그리고 메소드에 따라서 해결사 상태가 업데이트 된다.

Caffe 모델들과 같이, Caffe 해결사도 CPU와 GPU 모드에서 작동한다.

## 1.메소드 (Method)
해결사 메소드는 손실 최소화의 일반적 최적화 문제를 언급한다. 데이터세트 D에 대하여 , 최적화 목적은 데이터 셋을 걸쳐 모든 |D| 데이터 사례에 대한 전체 평균 손실이다.
```
L(W) = \frac{1}{|D|} \sum_i^{|D|} f_W\left(X^{(i)}\right) + \lambda r(W)                        <-- TeX
```
여기서 fW(X(i))는 데이터 경우의 수에 대한 손실이고 r(W)는 가중치 λ를 가진 조직화 항(regularization term)이다. |D|는 매우 클 수 있지만, 그래서 실제로는, 우리가 이 목표의 확율적 근사치를 사용하는 각각의 해결사 반복에 있어, N<<|D| 경우의 최소 집단을 그린다.
```
L(W) \approx \frac{1}{N} \sum_i^N f_W\left(X^{(i)}\right) + \lambda r(W)                        <-- TeX
```
모델은 정방향과정에서는 fw를 연산하고, 역방향 과정에서는 그래디언트 ∇fw를 연산한다.
파라미터 업데이트 ΔW는 에러 그래디언트 ∇fw, 조직화 그래디언트(regularization gradient)∇r(W), 그리고 다른 특정한 각각의 메소드 부터의 해결사에 의해 생성된다
### 확율경사하강 SGD

Stochastic gradient descent (type: "SGD") updates the weights WW by a linear combination of the negative gradient ∇L(W)∇L(W) and the previous weight update VtVt. The learning rate αα is the weight of the negative gradient. The momentum μμ is the weight of the previous update.

Formally, we have the following formulas to compute the update value Vt+1Vt+1 and the updated weights Wt+1Wt+1 at iteration t+1t+1, given the previous weight update VtVt and current weights WtWt: