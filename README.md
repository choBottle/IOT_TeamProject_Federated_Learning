# 🤖 IOT_TeamProject_Federated_Learning
**사물인터넷 연합학습 팀 프로젝트**

## 프로젝트 소개
본 프로젝트는 **연합 학습 (Federated Learning)** 기법을 활용하여 **IoT 환경**에서의 데이터 프라이버시 보호 및 효율적인 모델 학습을 목표로 수행되었습니다.

### 주요 목표
* 분산된 IoT 기기 환경에서 데이터 공유 없이 전역 모델을 훈련합니다.
* 다양한 연합 학습 알고리즘 (FedProx, FedAvg 등) 및 시뮬레이션 환경을 구현합니다.
* 학습된 모델의 성능 및 통신 효율성을 분석합니다.

## 🛠️ 환경 설정 및 설치 (실행/설치 매뉴얼)

프로젝트를 실행하기 위해서는 다음 환경이 필요합니다.

### 1. Python 환경 설정
Python 3.x 버전 환경을 권장하며, 가상 환경 사용을 권장합니다.


### 가상 환경 생성 (선택 사항)
```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
.\venv\Scripts\activate   # Windows PowerShell
```
2. 필수 라이브러리 설치프로젝트에 필요한 모든 라이브러리를 설치합니다. (주로 PyTorch, NumPy, Matplotlib 등이 사용되었습니다.)
```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn argparse tqdm
# 필요에 따라 추가 라이브러리 설치 (예: tensorboard)
```

## 파일구조
IOT_TeamProject_Federated_Learning/
├── .idea/ # IDE 설정 파일 (PyCharm/IntelliJ 등)  
├── code/ # 🌟 핵심 소스 코드 폴더  
│ ├── extend/ # 확장 알고리즘 및 추가 기능 코드  
│ │ ├── fedprox_all_extended.py # FedProx 확장 알고리즘 실행 파일  
│ │ └── fedprox_stragglers.py # Straggler 처리 로직 포함 FedProx 실행 파일  
│ ├── run_synthetic_min.py # 합성 데이터셋 이용 시뮬레이션 실행 파일  
│ └── ... # 기타 구현 파일  
├── graph/ # 결과 시각화 스크립트 폴더  
│ └── graph_figure_1.py # 그래프 생성 스크립트   
├── results/ # 학습 결과, 로그 파일 저장소  
│ └── log_file_name.csv # 학습 결과 로그 파일   
├── [사물인터넷-오후반]_팀2_프로젝트2_발표자료.pptx # 🌟 제출 자료: 발표자료  
└── README.md # 🌟 제출 자료: 실행/설치 매뉴얼   

## 🚀 프로젝트 실행 방법
code/extend/ 폴더 내의 주요 .py 파일들을 실행하여 연합 학습 시뮬레이션을 수행합니다.

### 1. FedProx 확장 알고리즘 실행 (예시: fedprox_all_extended.py)
```bash
# 코드 디렉토리로 이동
cd code/extend

# 실행 예시: dataset_name을 'mnist', 'fmnist', 또는 다른 데이터셋 이름으로 지정
python fedprox_all_extended.py --dataset_name 'mnist' --epochs 100 --learning_rate 0.01 --num_clients 10
```
인자,설명
--dataset_name,"사용할 데이터셋 지정 (예: mnist, fmnist, shakespeare 등)"
--epochs,총 학습 라운드 수
--learning_rate,클라이언트 로컬 학습률
--num_clients,시뮬레이션에 참여할 클라이언트 수

| 인자 | 설명 |
|---|---|
| `--dataset_name` | 사용할 데이터셋 지정 (예: mnist, fmnist, shakespeare 등) |
| `--epochs` | 총 학습 라운드 수 |
| `--learning_rate` | 클라이언트 로컬 학습률 |
| `--num_clients` | 시뮬레이션에 참여할 클라이언트 수 |

### 2. Straggler 처리 로직 실행 (fedprox_stragglers.py)
지연되거나 응답하지 않는 클라이언트 (Straggler)를 처리하는 로직을 포함한 FedProx를 실행합니다.
```bash
cd code/extend
python fedprox_stragglers.py --dataset_name 'mnist' --straggler_rate 0.2
```
--straggler_rate: Straggler 클라이언트가 될 비율 (예: 0.2는 20%)

### 3. 합성 데이터셋을 이용한 실행 (run_synthetic_min.py)
```bash
# code/extend에서 code 폴더로 이동
cd .. 
python run_synthetic_min.py
```

### 4. 결과 그래프 생성 (graph/ 폴더)
```bash
# graph 디렉토리로 이동
cd graph

# 실행 예시
python graph_figure_1.py --log_file_path '../results/log_file_name.csv'
```

## 🤝 기여자 (Contributors)
| 역할 | GitHub 사용자 이름/링크 | 주요 담당 역할                                                 |
|---|------------------|----------------------------------------------------------|
| 팀장 | 조병현(Chobottle)   | 전체 프로젝트 관리, 연합학습 논문 선정, 발표 자료 준비, 발표, 연합학습 코드 제작 및 자료 전달 |
| 팀원 | 이대규              | 발표 자료 준비 및 논문 종류 파악, 발표, 연합학습 개념 파악    |
| 팀원 | 안태현              | 발표 자료 준비 및 논문 종류 파악, 발표, 연합학습 개념 파악        |

## 💡 프로젝트 회고 및 느낀점 (Conclusion & Reflection)
### 1. 학술적 성과에 대한 아쉬움과 도전
본 프로젝트는 연합 학습(Federated Learning) 분야의 주요 논문인 **「FEDERATED OPTIMIZATION IN HETEROGENEOUS NETWORKS (FedProx)」**의 핵심 가설을 직접 재현하고 검증하는 것을 목표로 했습니다. 그러나 현실적인 실험 환경 구축의 어려움과 복잡성으로 인해, 모든 실험 조건에서 논문이 제시하는 결과와 완벽하게 일치하는 패턴을 도출하지 못했다는 점에 큰 아쉬움이 남습니다.

특히, 데이터의 비동질성(Non-IID)이 심한 환경이나 시스템 이질성(Systems Heterogeneity)을 모사하는 환경에서, FedProx(μ > 0)가 FedAvg(μ = 0) 대비 통계적으로 명확하게 우위를 점하는 결과를 재현하는 데 일부 한계가 있었습니다. 이는 하이퍼파라미터 튜닝, 데이터셋 분할 방식의 미세한 차이, 시뮬레이션 환경의 불완전성 등 다양한 요인에서 기인했을 것입니다.

하지만, 발표 자료의 '결론' 섹션에서 확인할 수 있었듯이, MNIST 및 FEMNIST 환경과 Straggler(지연 클라이언트) 비율 변화 실험에서는 FedProx가 FedAvg 대비 더 일관성 있고 안정적인 수렴 성능을 보이며 논문의 핵심 가설을 부분적으로 성공적으로 재확인했습니다. 이처럼 복잡한 분산 환경에서 알고리즘의 강건성(Robustness)을 직접 눈으로 확인하는 과정 자체가 소중한 경험이었습니다.

### 2. 연합 학습 분야에 대한 깊이 있는 이해

결과물의 완벽성 여부와 관계없이, 이번 프로젝트를 통해 **연합 학습(Federated Learning)**이라는 분산 학습 패러다임에 대해 깊이 있는 정보를 공부하고 체계적으로 정리할 수 있었다는 점이 가장 큰 수확입니다.

이론 학습: 「FEDERATED OPTIMIZATION IN HETEROGENEOUS NETWORKS」 논문을 비롯해 「Federated Learning: Challenges, methods, and future directions」 등의 문헌을 분석하며, FedAvg, FedProx와 같은 핵심 알고리즘의 원리, Non-IID 문제, 시스템 이질성 문제 등 연합 학습의 근본적인 도전 과제들을 명확히 이해할 수 있었습니다.

실제 구현 경험: 이론으로만 접하던 알고리즘을 실제로 코드로 구현하고, 클라이언트 참여율(C), 로컬 에폭(E), 근사 항 계수(μ) 등 다양한 하이퍼파라미터를 변경해보면서 알고리즘이 동작하는 메커니즘과 성능에 미치는 영향을 직접 체험했습니다.

문제 해결 능력: 실험 결과가 예상과 다를 때마다 데이터를 재분석하고 코드를 디버깅하는 과정을 거치면서, 분산 컴퓨팅 환경에서의 실제적인 문제 해결 능력을 기를 수 있었습니다.

이러한 경험은 향후 IoT, AI, 분산 시스템 등 어떤 분야로 나아가더라도 개인 데이터 보호와 효율적인 엣지 컴퓨팅을 고민하는 데 중요한 밑거름이 될 것이라 확신합니다. 비록 완벽한 결과는 아니었지만, 연합 학습의 개념과 가치를 실질적으로 학습할 수 있었다는 점에서 매우 유익한 프로젝트였습니다.

