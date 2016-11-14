# CAFFE 입문서 [(Caffe Tutorial)](http://caffe.berkeleyvision.org/tutorial/)

Caffe는 Deep Learning Framework로 이 입문서는 deep learning의 원리, 구성 그리고 사용법에 대해 설명한다. 
이것은 실용적인 가이드이자 framework 입문서이지만, deep learning의 전체 역사와 맥락 그리고 
한계에 대해서는 다루지 않는다. 이 입문서는 가능한 설명을 주며 기계학습의 배경지식과 신경망이 도움이 될 것이다.

## 원리
한 챕터마다, caffe를 다음과 같이 설명할 것이다.</n>
표현 : 모델과 최적화는 코드를 대신해서 평문 개요로서 정의된다.
속도 : 산업과 연구분야 쪽에서 수많은 데이터와 최신의 모델에 있어 속도는 중요하다.
모듈성 : 새로운 업무와 환경은 유연성과 확장성을 요구한다.
공개성 : 과학적이고 응용된 진전은 공동의 코드, 참조 모델들과 재생산성을 요구한다.
공동성 : 학문적 연구, 초기 프로토타입 그리고 산업분야의 응용품들 모두가 합동 연구회와 BSD-2프로젝트의 분야로 강하게 공유하고 있다.
이러한 원리들이 프로젝트를 이끌어 간다.
그리고 다음과 같은 항목을 이 입문서에서 알려주고자 한다.
1.	Nets, layers, Bolbs : ‘Caffe’ 모델의 분석
2.	Forward / Backward : 계층화로 구성된 모델의 필수적인 컴퓨테이션
3.	Loss : 학습되어야할 업무를 손실로 정의한다.
4.	Layer Catalogue : 레이어가 모델링과 컴퓨테이션의 기본단위로서 ‘caffe’ 카탈로그는 최신모델에 대한 레이어를 포함한다.
5.	Interfaces : 명령 라인, Python, Matlab Caffe를 사용한다.
6.	Data : 모델 인풋에 대하여 어떻게 caffe화를 할 것인가
7.	Caffeinated Convolution : 어떻게 카페가 컨볼루션을 계산할까 (좀 더 자세한 사항)

## 심층학습 (Deeper Learning)
우리가 다루는 튜토리얼을 수행하는 심층학습에 대해 도움되는 온라인에 공개된 참고사항이 있다. 
이러한 것은 입문사항과 발전된 요소, 배경지식과 역사 그리고 최신의 진보기술을 다룬다.
CVPR’14로부터 [시각에 대한 심층학습(Deep Learning)에 대한 튜토리얼](https://sites.google.com/site/deeplearningcvpr2014/)은 연구자들에게 좋은 동반 입문서이다. 
Caffe 튜토리얼로부터 실제 기반과 프레임워크를 알게된다면, CVPR’14 tutorial에서 향상된 연구방향과 
기반적인 아이디어를 탐구할 수 있을 것이다.
이 입문서는 Michael Nielsen에 의한 [신경망과 심층학습](http://neuralnetworksanddeeplearning.com/index.html/)의 무료 온라인 드래프트를 제공한다. 
실제로 신경망과 ‘backpropagation’이 작동하는 방법을 다루는 챕터들이 이러한 분야가 처음이라면 도움이 될 것이다.
이러한 최근 학문적 튜토리얼은 기계학습과 영상분야의 연구자들을 위한 심층학습에 대해 언급한다.
코드와 회로상에서 신경망에 대한 해석으로, Andrej Karpathy (Stanford)에 의해 작성된 
[프로그래머의 전망으로부터 이해하는 신경망들](http://karpathy.github.io/neuralnets/)를 확인해라.