# DDXPlus의 공개 목록은 대화형 과제에서 정답 질환을 얼마나 맞히는가

**Do DDXPlus Public Lists Alone Identify the True Disease?**

## Abstract

DDXPlus는 대화형 감별진단 에이전트를 평가하는 합성 환자 벤치마크이고 49개 질환마다 증상과 병력의 목록을 확률 없이 공개한다. 이 연구는 학습 없이 이 공개 목록만으로 정답 질환을 얼마나 맞히는지 쟀다. 공식 규칙에서 에이전트는 환자의 나이, 성별, 초기 evidence 1개를 받고 최대 30개까지 질문한다. 이 규칙에서 공개 목록만 쓰고 기대 정보이득으로 질문을 고르는 Bayes 방법을 평가했다. 비교를 위해 목록에 train 빈도를 더한 방법과, 문헌의 Bayes 실험설계 기준선인 BED를 다시 구현해 평가했다. 설정은 validation 세트에서 정하고 test 세트 134,529명에서 평가했다. 세 세트 어디에도 정답 질환의 목록 밖 양성 evidence를 가진 환자는 없었다. 목록 기반 방법은 환자의 98.44%(95% 신뢰구간 98.38–98.51)에서 정답 질환을 맞혔고 평균 10.35개의 evidence를 모았다. 같은 목록으로 질문을 무작위로 고르면 88.45%였다. train 빈도를 더하면 질문 수를 맞춘 모든 비교에서 정확도가 높았다. train 빈도와 응답의 값을 함께 쓰면 99.30%였다. BED 재구현은 보고값 99.47%를 재현했다. BED의 시뮬레이터는 공식 규칙에서 "아니오"인 기록된 기본값을 양성으로 답했고, 공식 규칙의 답을 맞게 넣으면 BED의 정확도는 99.22–99.57%였다. 정답 질환의 목록 밖 양성 evidence를 하나 넣으면 이를 물은 환자(2.98%)에서 목록 기반 방법의 정확도가 95.79%에서 18.72%로 떨어졌다. 공개 목록만으로도 높은 정확도에 이르지만, 이 정확도는 합성 자료의 성질에 기대므로 실제 환자에서의 진단 성능을 뜻하지 않는다. 대화형 결과는 같은 조건의 목록 기반 기준선, 시뮬레이터의 응답 규칙, 목록 밖 증상을 넣었을 때의 정확도와 함께 보고해야 한다.

**Keywords:** Diagnosis, Differential; Diagnosis, Computer-Assisted; Bayes Theorem; Knowledge Bases; Benchmarking

## 1. Introduction

문진으로 증상과 병력을 모아 진단 후보를 좁히는 과정을 자동화하려는 연구는 Bayes 정리를 쓴 초기 컴퓨터 진단 [1,2]에서 시작해, 환자에게 물을 질문을 스스로 고르는 대화형 진단 에이전트 [3,4]로 이어졌다. DDXPlus [5]는 이런 에이전트를 평가하는 벤치마크로, 49개 질환의 합성 환자 약 130만 명을 담고 있다. DDXPlus는 증상과 병력을 함께 evidence라 부른다. 대화형 과제에서 에이전트는 환자의 나이, 성별, 초기 evidence 1개를 받고 evidence를 하나씩 물은 뒤 감별진단을 낸다. 문헌의 에이전트는 train 환자로 학습한다 [5-9]. 최근에는 대규모 언어 모형인 LLM을 쓴 에이전트의 평가에도 DDXPlus나 그 파생 사례가 쓰이며 [10-12], train 빈도로 만든 확률을 LLM과 함께 쓰는 방법도 나왔다 [13,14].

DDXPlus의 생성기는 비공개 의학 지식베이스와 인구조사 자료를 합성 환자 생성 소프트웨어인 Synthea에 넣어 환자를 만든다 [5,15]. 이 지식베이스의 확률은 나이와 성별에 따라 달라진다. 공개 자료에는 질환별 evidence 목록, 질환의 중증도, evidence의 질문과 값이 들어 있지만 확률은 들어 있지 않다. 이 목록이 생성기가 각 질환에서 만들 수 있는 evidence의 범위를 담고 있다면, 환자 자료로 학습하지 않고 목록만 써도 이 과제의 상당 부분이 풀릴 수 있다. 공개 목록의 이진 행렬만 쓰는 대화형 기준선을 보고한 연구가 하나 있지만 그 기준선은 1,000명에서 질문 10개 이내로 평가되었고 확률이 아닌 점수를 썼다 [16]. DDXPlus의 공식 규칙과 test 세트 전체에서 공개 목록만으로 이 과제가 얼마나 풀리는지는 보고되지 않았다.

test 세트 전체에서 평가된 가장 가까운 선행연구는 Bayes 실험설계 기준선인 BED [17]다. BED는 강화학습 에이전트인 CASANDE [8]의 비교 기준선으로, 경사 기반 학습 없이 공개 목록과 train 빈도 [18]로 Bayes 실험설계의 효용이 가장 큰 질문을 골라 묻는다. CASANDE 논문은 BED의 정확도를 99.47%, 평균 수집 evidence 수를 5.47개로 보고했다. BED는 진단 방법으로 제시되었고 그 결과는 공개 목록, 빈도, 응답의 값을 함께 쓴 설정 하나로만 보고되었다. 이 결과에서는 빈도와 응답의 값이 더하는 몫을 공개 목록만으로 얻는 정확도와 나눠 볼 수 없다. 문헌의 대화형 결과는 환자를 대신해 답하는 시뮬레이터의 응답 규칙이 서로 다른 조건에서 얻어졌다. CASANDE의 시뮬레이터는 다른 질문에 딸린 하위 질문의 답을 채우고 BED는 자체 시뮬레이터로 평가되었다 [18].

이 연구는 새 진단 방법을 제안하지 않고 벤치마크를 잰다. 질문은 하나다. DDXPlus의 공식 규칙에서 학습 없이 공개 목록만으로 정답 질환을 얼마나 맞히는가. 이를 test 세트 전체에서 재고 그 정확도가 목록의 어떤 성질과 방법의 어느 요소에서 오는지 확인한다. 환자에게 목록에 없는 증상을 넣으면 정확도가 얼마나 낮아지는지도 잰다. 이어 같은 규칙에서 목록에 train 빈도와 응답의 값을 더한 방법과 BED를 평가해, 공개 목록만으로 얻는 수준을 문헌의 보고값과 같은 조건에서 읽을 수 있게 한다. 이때 BED의 시뮬레이터가 공식 규칙과 다르게 답하는 부분이 BED의 결과를 얼마나 바꾸는지도 잰다.

## 2. Materials and Methods

### 1) 자료

DDXPlus의 공개 자료 [19]를 썼다. 환자 기록은 나이, 성별, 정답 질환, 초기 evidence, 기록된 evidence, 정답 감별진단으로 이루어진다. 정답 감별진단은 질환과 그 확률의 목록이다. evidence는 223개이고, 이진 208개, 범주형 10개, 다중선택 5개다. 범주형과 다중선택 evidence는 값을 가지며 증상이 없음을 뜻하는 기본값이 정해져 있다. 범주형과 다중선택 가운데 14개는 통증, 피부 병변, 부종을 묻는 세 질문에 딸린 하위 질문이고 이 세 질문을 상위 질문이라 부른다. 예를 들어 통증의 하위 질문에는 통증 부위를 묻는 다중선택 evidence와 통증 강도를 묻는 범주형 evidence가 있다. 이 연구는 기록된 이진 evidence와, 기본값이 아닌 값이 기록된 범주형과 다중선택 evidence를 양성 evidence라 부른다.

공개 자료에는 질환마다 그 질환의 evidence 목록이 있다. 이 연구는 이 49개 목록을 공개 목록이라 부르고, 49개 질환 × 223개 evidence의 이진 행렬로 썼다. 두 질환의 목록은 각각 다른 한 질환의 목록에 모두 포함된다. 안정형 협심증의 목록은 불안정형 협심증의 목록에, 만성 부비동염의 목록은 급성 부비동염의 목록에 포함된다.

분할은 공식 분할을 그대로 썼다. train 세트(1,025,602명)는 빈도를 세고 아래 test 세트의 두 부분집합을 정하고 자료의 성질을 재는 데에만 썼다. validation 세트(132,448명)에서 설정을 고르고 요소 분석을 했다. test 세트(134,529명)에서 평가했다. test 세트의 결과는 두 부분집합으로도 나눠 보고한다. 하나는 나이, 성별, 초기 evidence, 기록된 evidence와 그 값이 모두 같은 환자가 train 세트에 없는 132,540명이다. 다른 하나는 LLM 연구에서 쓰는 StreamBench [20]의 test 사례와 기록이 같은 1,764명이다.

train과 validation 세트 환자의 특성은 Supplementary Table S1에 있다.

이 연구는 공개된 합성 환자 자료만 썼고 사람을 대상으로 한 자료를 쓰지 않았다.

### 2) 대화형 평가 규칙

평가는 DDXPlus 논문과, 그 저자들이 DDXPlus에서 대화형 에이전트를 평가한 코드의 규칙을 따랐다 [5,18]. 이 연구는 이 규칙을 공식 규칙이라 부른다. 이진 evidence의 응답, 하위 질문의 답을 채우는지, 같은 질문을 다시 묻지 않는 규칙은 논문에 없고 코드에만 있다. 규칙마다 출처는 Supplementary Table S2에 있다. 에이전트는 환자의 나이, 성별, 초기 evidence 1개를 받고 시작한다. 한 번에 evidence 하나를 묻고 같은 질문은 다시 묻지 않는다. 초기 evidence 뒤에 최대 30개까지 물을 수 있다. 수집 evidence 수는 초기 evidence를 포함하므로 최대 31이다.

환자의 답은 시뮬레이터가 환자 기록에서 만들며 이 연구는 그 규칙을 응답 규칙이라 부른다. 공식 규칙의 응답 규칙은 다음과 같다. 이진 evidence는 기록되어 있으면 "예"다. 범주형은 값 하나를, 다중선택은 값을 모두 알려 준다. 기록되지 않았거나 기록된 값이 기본값이면 "아니오"로 본다. 응답 방식은 두 가지를 평가했다. 이진 응답 방식에서 에이전트는 "예"와 "아니오"만 받는다. 값 단위 응답 방식에서는 범주형과 다중선택 evidence의 값도 받는다.

하위 질문은 상위 질문과 무관하게 물을 수 있고, 한 질문의 답으로 다른 질문의 답을 채우지 않는다. 이 평가 코드의 시뮬레이터 [18]는 답을 채우지만 DDXPlus 논문은 이 규칙을 적지 않았다. 채운 답은 질문 수에 세지 않으므로, 이 연구는 채우지 않는 쪽을 주 규칙으로 두었다. 채우는 규칙에서는 상위 질문이 "아니오"면 하위 질문을 "아니오"로, 하위 질문이 "예"면 상위 질문을 "예"로 채운다. 이 규칙의 영향은 민감도 분석으로 평가했다.

에이전트는 마지막에 49개 질환의 확률분포를 낸다. 이 연구는 그 1위가 정답 질환인지를 잰다. 정답 감별진단은 환자를 만든 생성기가 아니라 별도의 상용 진단 시스템이 붙인 레이블이므로 [5] 목표로 삼지 않았다.

### 3) 진단 방법

이 연구는 두 진단 방법을 평가했다. 공개 목록만 쓰는 목록 기반 방법 P1과, train 세트의 빈도로 확률을 추정하는 빈도 기반 방법 P2다. 두 방법 모두 49개 질환의 사후분포를 Bayes 정리로 갱신하며 질환이 주어지면 evidence가 서로 독립이라고 가정한다. 확률의 정의는 Supplementary Methods 1에 있다.

P1은 질환의 목록에 evidence가 있으면 "예"의 확률을 α로, 없으면 ε로 둔다. 사전확률은 균등하다. 응답은 이진 응답 방식으로 받고 시작 입력 가운데 초기 evidence만 쓴다. P1은 환자 자료에서 확률을 추정하지 않는다. α와 ε는 validation 세트에서 골랐다.

P2는 질환의 사전확률과 질환별 evidence의 확률을 train 세트의 빈도로 추정한다. 빈도에는 1을 더하는 Laplace 평활을 적용했다. train 세트에 정답 질환의 목록 밖 양성 evidence가 없으면 목록 밖 evidence의 빈도는 0이고 목록의 정보가 빈도에 그대로 들어 있다. 이 성질은 결과 1)에서 확인했다. 그래서 P2는 목록에 빈도를 더한 방법이다. P1과 P2는 사전확률, 목록 안 evidence의 확률, 목록 밖 evidence의 확률이 함께 다르므로, 두 방법의 차이를 한 요인의 효과로 나누지 않았다. P2에는 응답 방식과 나이·성별 사용 여부에 따라 네 변형이 있다. 이 연구는 이를 P2 이진 응답, 나이와 성별을 쓰는 P2 이진 응답, P2 값 단위 응답, 나이와 성별을 쓰는 P2 값 단위 응답이라 부른다. 나이와 성별은 사전확률에만 넣었고 나이는 DDXPlus 공식 코드의 8개 구간 [21]으로 나눴다. 값 단위 응답에서 다중선택 evidence는 CASANDE 논문의 처리 [8]를 따라 선택지마다 따로 다뤘다.

두 방법은 기대 정보이득 [22]이 가장 큰 evidence를 묻는다. 기대 정보이득은 답을 들은 뒤 사후분포의 엔트로피가 평균적으로 줄어드는 양이다. 질문은 세 조건 가운데 하나가 먼저 충족되면 멈춘다. 첫째는 사후확률의 최댓값이 0.99 이상인 경우다. 둘째는 아직 묻지 않은 evidence의 기대 정보이득이 모두 10⁻⁶ nats 미만인 경우다. 셋째는 질문이 30개에 이른 경우다. 이 연구는 세 조건을 종료 조건이라 부르고 0.99를 종료 임계라 부른다. 종료 임계 0.99는 P1, P2의 네 변형, 그리고 P1에서 한 요소를 바꾼 방법에 똑같이 두었다. 동점 처리는 Supplementary Methods 2에 있다.

### 4) 비교 방법

BED는 CASANDE의 공개 코드 [18]에 든 BED 코드의 규칙대로 다시 구현했다. 지식으로는 그 코드에 든 train 통계 파일을 읽는다. 이 파일은 train 빈도를 담고 있고, 범주형과 다중선택 evidence는 공개 목록에 있으면 그 질환의 evidence로 들어 있다. BED는 나이와 성별을 쓰지 않고, 범주형과 다중선택 evidence의 값을 받으며 모든 질문의 효용이 0.01 미만이거나 질문이 30개에 이르면 멈춘다. BED의 효용은 답을 들은 뒤의 사후분포와 지금 사후분포 사이의 Kullback-Leibler 발산을 답의 확률로 평균한 값으로, 같은 확률에서 기대 정보이득과 같다. 응답에는 BED 코드의 자체 시뮬레이터를 썼다. 이 시뮬레이터는 공식 규칙과 몇 가지가 다르다. 그 가운데 하나는 공식 규칙에서 "아니오"인 기록된 기본값을 양성으로 답한다는 점이다. 세부는 Supplementary Methods 3에 있다. 이 차이가 얼마나 자주 나타나는지는 BED 재구현에서 셌다. 종료할 때까지 물은 범주형과 다중선택 질문 가운데, 공식 규칙으로는 "아니오"인데 BED의 시뮬레이터가 양성으로 답한 질문의 수와, 그런 답을 한 번 이상 받은 환자 수다. 재구현의 정확도와 평균 수집 evidence 수는 BED 코드를 validation 세트 전체에서 실행해 얻은 값과 비교했다.

BED에 공식 규칙의 답을 주는 평가도 했다. 질문 선택, 효용, 후보 제한, 종료 조건은 그대로 두고 이진 evidence와 기본값이 아닌 값은 공식 규칙대로 답했으며 정답 질환의 통계에서 답을 채우지 않았다. BED의 확률은 목록에 있는 범주형과 다중선택 evidence를 그 질환의 모든 train 기록이 가진 것으로 세어 만들었으므로, 공식 규칙에서 이런 evidence의 "아니오"를 확률에 넣는 방법은 하나로 정해지지 않는다. 그래서 세 방법을 모두 평가하고, 확률을 바꾼 효과와 질문 선택까지 바꾼 효과를 나눠 보려고 넷째 방법을 더했다. 첫째는 BED의 음성 답 식을 그대로 쓰는 것이다. 둘째는 그 evidence를 가진 질환에는 train 환자에서 기본값의 비율을, 가지지 않은 질환에는 1을 주는 것이다. 셋째는 모든 질환에 1을 주어 "아니오"에서 정보를 얻지 않는 것이다. 넷째는 둘째 방법의 확률을 질문의 효용을 계산할 때도 쓰는 것이다.

BED와 P2는 종료 조건도 다르다. 그래서 종료 조건을 서로 바꿔 평가했다. BED는 사후확률의 최댓값이 0.99 이상이면 멈추게 했고 P2 값 단위 응답과 아래의 P2 기록 포함 응답은 아직 묻지 않은 evidence의 기대 정보이득이 모두 0.01 nats 미만이면 멈추게 했다. 질문 선택은 종료 조건과 무관하므로 질문 순서는 바뀌지 않는다.

BED의 시뮬레이터가 기록된 기본값을 양성으로 답하면, 에이전트는 범주형과 다중선택 evidence가 값과 무관하게 환자 기록에 있는지를 알게 된다. 이 연구는 이 정보를 기록 여부라 부른다. 이 정보의 효과는 validation 세트에서 P2 값 단위 응답에 기록 여부를 함께 알려 주어 쟀다. 확률은 이 답에 맞춰 train 세트의 빈도로 추정했고 사전확률, 평활, 질문 선택, 종료 조건은 P2 값 단위 응답과 같다. 이 변형을 P2 기록 포함 응답이라 부른다.

하위 질문의 답을 채우는 규칙의 민감도 분석에서는 P1과 P2의 네 변형에 설정을 바꾸지 않고 이 규칙을 적용해 validation과 test 세트에서 평가했다. 채운 답은 물어서 받은 답과 같은 방식으로 사후분포에 반영하고 다시 묻지 않았다.

질문을 하지 않는 기준선 두 가지를 두었다. 하나는 train 세트에서 가장 흔한 질환을 답하는 것이고, 다른 하나는 초기 evidence만 반영한 P1의 사후분포로 답하는 것이다. 223개 evidence 모두의 답을 질문 없이 주는 참조값도 구했다. 양성 evidence를 모두 담는 목록을 가진 질환을 고르는 목록 대조, P1의 확률을 모든 답에 적용한 값, 나이와 성별을 쓰지 않는 P2의 확률을 이진 응답과 값 단위 응답으로 모든 답에 적용한 값이 여기에 든다.

질문 순서의 영향을 보려고 P1의 질문 선택만 바꾼 두 방법을 평가했다. 하나는 후보 질환들의 목록 안에서 무작위로 묻는다. 후보 질환은 초기 evidence를 포함한 지금까지의 양성 evidence 가운데 목록 밖에 있는 것이 가장 적은 질환들이다. 무작위 순서는 다섯 번 바꿔 평균을 냈다. 다른 하나는 공개 목록 없이 train 세트에서 양성인 환자가 많은 evidence부터 묻는다. 이 연구는 두 방법을 무작위 질문과 빈도순 질문이라 부른다. 세부는 Supplementary Methods 4에 있다.

### 5) 목록 밖 양성 evidence를 넣은 시험

DDXPlus 환자에게 정답 질환의 목록 밖 양성 evidence가 없다는 성질이 정확도에 얼마나 기여하는지 보려고, 이 성질을 깬 기록에서 평가했다. test 세트의 환자마다 정답 질환의 목록에 없는 이진 evidence를 1개 또는 3개 무작위로 골라 "예"로 기록했다. 넣은 evidence는 에이전트가 그것을 물을 때에만 답으로 드러난다. 이는 정답 질환과 무관한 증상이나 병력을 함께 가진 환자를 단순하게 흉내 낸 것이다.

P1, P2 이진 응답, P2 값 단위 응답을 설정을 바꾸지 않고 평가했다. 목록 밖 evidence에 "예"의 확률을 더 크게 주면 이 시험의 결과가 달라지는지 보려고 P1의 ε를 10⁻⁴에서 10⁻²로 바꾼 방법도 평가했다. 정확도는 전체 환자와, 넣은 evidence를 한 번 이상 물은 환자에서 구했다. 넣은 evidence의 답을 듣기 전까지는 문답이 같으므로 이 환자들은 넣기 전과 후에 같다.

### 6) 요소 분석

요소 분석은 validation 세트에서만 했다. P1의 한 요소를 바꾸고 나머지는 그대로 두었다. 바꾼 요소는 다섯 가지다. 첫째, 질문의 답 가운데 "예"만 또는 "아니오"만 사후분포에 반영했다. 반영하지 않은 답도 질문 수에 세고 다시 묻지 않았으며 질문 선택과 종료에는 그 사후분포를 썼다. 초기 evidence는 두 경우 모두 반영했다. 둘째, α는 0.5로 두고 ε를 0.1, 10⁻², 10⁻³, 10⁻⁶, 10⁻⁹로 바꿨다. 셋째, 질문 선택을 바꿨다. 후보 질환들의 목록에 가장 많이 든 evidence를 묻는 방법, 무작위 질문, 빈도순 질문이다. 넷째, 하위 질문의 처리를 바꿨다. 하위 질문의 답을 채우는 규칙, 상위 질문이 "예"일 때만 하위 질문을 묻는 규칙, 하위 질문을 묻지 않는 규칙이다. 다섯째, 균등 사전확률을 1을 더해 평활한 train 세트의 질환 빈도로 바꿨다.

### 7) 설정 선택

validation 세트에서 고른 값은 P1의 α와 ε뿐이다. 후보는 α 0.3, 0.5, 0.7과 ε 10⁻², 10⁻³, 10⁻⁴의 아홉 조합이다(Supplementary Table S3). 정확도를 백분율 소수 둘째 자리까지 비교해 가장 높은 조합을 고르고 같으면 평균 수집 evidence 수가 적은 조합을, 그것도 같으면 나열 순서가 앞선 조합을 골랐다. 선택된 값이 후보의 끝 값이면 그쪽으로 한 칸 넓힌 값도 평가했고 이 값은 선택에 쓰지 않았다. 종료 임계와 평활 값은 고르지 않고 고정했다. 종료 임계는 정확도와 수집 evidence 수를 맞바꾸는 값이므로, 임계를 0.9, 0.95, 0.99, 0.999로 바꾼 결과를 함께 보고한다.

### 8) 평가 지표

일차 지표는 정답 질환 정확도다. 마지막 확률분포의 1위가 정답 질환인 환자의 비율로, 문헌에서 GTPA@1이라 부르는 지표에 해당한다 [5]. 1위가 여러 질환의 동점이고 정답이 그 안에 있으면 동점인 질환 수로 나눈 점수를 주었다. 또 하나의 지표는 평균 수집 evidence 수로, 문헌에서 IL이라 부르는 상호작용 길이에 해당한다 [5]. 감별진단 지표 가운데 감별진단 F1과 양성 evidence 수집 비율은 P1의 값을 본문에도 적었다. 공식 코드의 식으로 계산한 정확도와 감별진단 지표는 Supplementary Table S4에 실었고 그 정의는 Supplementary Methods 5와 6에 있다.

종료 임계와 무관하게 비교하려고 질문 수에 따른 정확도도 구했다. P1과 P2는 종료 조건 없이 정해진 수만큼 물었다. BED는 정해진 수까지 묻되, 효용이 0보다 큰 질문이 남지 않으면 더 묻지 않고 그때의 사후분포를 썼다. 정확도가 95%에 처음 이르는 질문 수도 함께 적었다. 사후확률은 방법마다 다른 확률 모형에서 나오고 이 연구는 그 보정을 평가하지 않았으므로 같은 종료 임계가 같은 정답 확률을 뜻한다고 볼 수 없다. 두 방법의 정확도는 질문 수를 맞춘 지점과, 네 종료 임계에서 얻은 정확도와 수집 evidence 수의 쌍을 함께 놓고 비교했다.

정확도는 정답 질환별로도 구했다. validation 세트에서는 환자를 양성 evidence를 모두 담는 목록이 정답 질환 하나뿐인 환자와 그렇지 않은 환자로 나눠서도 구했다. 이 연구는 앞의 환자를 목록 대조로 정답이 하나로 정해지는 환자, 뒤의 환자를 정해지지 않는 환자라 부른다. 두 환자군에서 P1, P2 이진 응답, P2 값 단위 응답, P2 기록 포함 응답, BED 재구현의 정확도와 평균 수집 evidence 수를 구했고 방법마다 잃은 점수 가운데 정답이 하나로 정해지지 않는 환자에서 나온 몫을 구했다. 잃은 점수는 환자마다 1에서 정확도 점수를 뺀 값을 더한 것이다. P1, P2 이진 응답, P2 값 단위 응답의 잃은 점수는 두 환자군과 질문 상한 도달 여부로 다시 나눴고, P1이 1위로 답한 질환과 정답 질환의 쌍을 셌다.

### 9) 자료의 성질과 문헌 보고값

자료의 성질은 세 가지를 쟀다. 첫째는 환자의 양성 evidence가 공개 목록 안에 있는지다. 정답 질환의 목록 밖에 양성 evidence를 가진 환자 수를 train, validation, test 세트에서 셌고 목록 대조로 정답이 하나로 정해지는 환자의 비율을 validation과 test 세트에서 구했다. 둘째는 목록에 있는 evidence가 그 질환의 환자 기록에 얼마나 나타나는지다. 목록의 질환과 evidence 쌍마다 그 질환의 train 환자 가운데 evidence가 양성인 비율을 구했다. train과 validation 세트의 기록에서는 범주형과 다중선택 evidence가 정답 질환의 목록에 있을 때 기록되어 있는지와, 목록에 없을 때 기록되어 있지 않은지를 확인했다. 목록이 다른 질환의 목록에 모두 포함되는 두 쌍에서는, 큰 목록을 가진 질환의 validation 환자 가운데 양성 evidence가 모두 작은 목록 안에 있는 환자의 비율을 구했다. 셋째는 정답 감별진단이 정답 질환과 얼마나 맞는지이고, validation 세트에서 쟀다. 정답 감별진단에서 확률이 가장 큰 질환이 정답 질환인 환자의 비율을 구했고 가장 큰 확률이 여러 질환의 동점이면 정답 질환이 그 안에 있을 때 맞은 것으로 셌다. 또 정답 감별진단의 확률 가운데 환자의 양성 evidence를 모두 담지 못하는 목록의 질환에 놓인 몫을 환자마다 구해 평균했다.

문헌 보고값은 DDXPlus 환자에서 1위 진단이 정답 질환과 같은 환자의 비율을 보고한 연구의 원문에서 평가 조건과 함께 옮겼다. 자유 텍스트 진단과 정답의 일치를 LLM이 채점한 연구 [11,12]는 넣지 않았다.

### 10) 통계 분석

비율에는 Wilson 95% 신뢰구간 [23]을 달았고 동점을 나눠 센 정확도에도 같은 구간을 근사로 구했다. 평균과, 같은 환자에서 구한 두 방법의 차이에는 환자를 복원추출하는 bootstrap 2,000회의 백분위 95% 신뢰구간 [24]을 달았다. 신뢰구간은 환자 표집의 변동만 반영하고 여러 비교의 신뢰구간은 다중비교에 맞춰 보정하지 않았다.

두 방법의 비교는 같은 환자에서 앞의 방법에서 뒤의 방법을 뺀 차이로 했다. 차이는 반올림하기 전의 값으로 구했으므로, 반올림한 두 값의 차와 끝자리가 다를 수 있다. P1과 P2의 네 변형 사이에서는 이웃한 네 쌍을 비교했다. P2 이진 응답과 P1, 나이와 성별을 쓰는 P2 이진 응답과 P2 이진 응답, P2 값 단위 응답과 P2 이진 응답, 나이와 성별을 쓰는 P2 값 단위 응답과 P2 값 단위 응답이다. BED 재구현은 P2 값 단위 응답과 비교했다. 차이는 종료 시점과 질문 5, 10, 20, 30개에서 구했고 앞의 네 쌍은 네 종료 임계에서도 구했다. 하위 질문의 답을 채우는 규칙은 이 규칙을 적용한 방법과 적용하지 않은 같은 방법을 비교했다. validation 세트에서는 P2 기록 포함 응답을 P2 값 단위 응답과, BED 재구현을 P2 기록 포함 응답과 P2 값 단위 응답과 비교했다. 이 세 쌍의 차이도 종료 시점과 질문 5, 10, 20, 30개에서 구했고 P2 기록 포함 응답과 P2 값 단위 응답의 차이는 네 종료 임계에서도 구했다. 비교마다 한쪽 방법만 맞힌 환자 수도 적었고 이 수는 동점을 공개 자료의 순서로 가른 정확도로 셌다.

사전에 정한 분석은 설정 선택, test 세트의 평가, 요소 분석이다. 나머지는 주 결과를 본 뒤에 설계한 탐색 분석이다. 이 가운데 목록 밖 양성 evidence를 넣은 시험, BED에 공식 규칙의 답을 준 평가, 종료 조건을 바꾼 평가는 validation 세트에서 먼저 하고 test 세트에서 했으며, 두 세트의 결과를 보고 설정을 바꾸지 않았다. 기록 여부의 효과와 목록 대조 결과, 질문 상한에 따른 분석은 validation 세트에서만 했다.

## 3. Results

### 1) 자료의 성질

정답 질환의 목록 밖에 양성 evidence를 가진 환자는 train, validation, test 세트 어디에도 없었다. 양성 evidence를 모두 담는 목록이 정답 질환 하나뿐인 환자는 validation 세트에서 92.35%, test 세트에서 92.40%였다.

반대로 목록에 있는 evidence가 그 질환의 환자에게 늘 나타나지는 않았다. 질환과 evidence의 쌍으로 센 목록 항목은 888개다. 이 가운데 46개는 train 세트에서 한 번도 양성이 아니었다. 그 질환의 train 환자 가운데 evidence가 양성인 비율이 5% 미만인 항목은 10.36%였고 99% 이상인 항목은 22.64%였다. train과 validation 세트의 기록에서 범주형과 다중선택 evidence는 정답 질환의 목록에 있으면 값이 기본값이어도 모두 기록되어 있었고 목록에 없으면 기록되어 있지 않았다. validation 세트의 급성 부비동염 환자 1,866명 가운데 622명(33.33%)은 양성 evidence가 모두 만성 부비동염의 목록 안에 있었고 불안정형 협심증 환자 2,748명 가운데 56명(2.04%)은 양성 evidence가 모두 안정형 협심증의 목록 안에 있었다. 공개 evidence 가운데 증상의 지속 기간을 묻는 것은 없었고 급성 부비동염의 목록에만 있는 evidence는 발열과 예방접종 여부 두 개였다. 불안정형 협심증의 목록에만 있는 evidence 네 개에는 최근 2주 사이의 악화와 안정 시 흉통이 들어 있었다.

validation 세트에서 정답 감별진단의 1위가 정답 질환인 환자는 73.38%였다. 정답 감별진단의 확률 가운데 평균 70.13%는 환자의 양성 evidence를 모두 담지 못하는 목록의 질환에 놓여 있었다.

### 2) test 세트의 정확도와 수집 evidence 수

validation 세트에서 P1의 아홉 후보는 97.72–98.42%의 정확도를 보였고 α 0.5와 ε 10⁻⁴가 선택되었다. 선택된 ε가 후보의 끝 값이어서 함께 평가한 ε 10⁻⁵의 세 조합은 97.79–98.41%였다(Supplementary Table S3). Table 1은 이 설정으로 test 세트의 모든 환자 134,529명을 평가한 결과다.

P1은 환자의 98.44%(95% 신뢰구간 98.38–98.51)에서 정답 질환을 맞혔고, 초기 evidence를 포함해 평균 10.35개(10.31–10.39)의 evidence를 모았다. 질문이 30개에 이르러 멈춘 환자는 3.27%였다. P1의 감별진단 F1은 30.88%, 양성 evidence 수집 비율은 22.35%였다(Supplementary Table S4). 나이, 성별, 초기 evidence, 기록된 evidence와 그 값이 모두 같은 환자가 train 세트에 없는 132,540명에서 P1의 정확도는 98.42%(98.36–98.49)였고 StreamBench와 같은 1,764명에서는 98.11%(97.36–98.65)였다(Supplementary Table S5).

같은 환자에서 구한 P1과 P2의 네 변형 사이의 차이는 다음과 같았다(Supplementary Table S6). 종료 임계 0.99에서 P2 이진 응답은 P1보다 정확도가 0.16%p(0.09–0.22) 높았고 수집 evidence가 3.08개(3.05–3.11) 적었다. 종료 임계를 0.9에서 0.999까지 바꾸면 P1은 98.11%와 9.02개에서 98.49%와 13.25개로, P2 이진 응답은 96.79%와 5.84개에서 98.86%와 8.91개로 달라졌다(Supplementary Table S7). 같은 임계에서 비교한 정확도 차이는 임계 0.9에서 −1.31%p, 임계 0.999에서 +0.37%p였다. P2 이진 응답은 임계 0.99에서 임계 0.999의 P1보다 적은 7.27개의 evidence로 더 높은 98.60%에 이르렀고, 정확도의 변동 폭은 P1에서 0.38%p, P2 이진 응답에서 2.07%p였다. 수집 evidence가 비슷한 지점에서는 P2 이진 응답이 8.91개로 98.86%, P1이 9.02개로 98.11%였다. 질문 수를 맞추면 P2 이진 응답이 P1보다 질문 5개에서 17.05%p(16.79–17.30), 10개에서 8.63%p(8.44–8.80), 20개에서 1.61%p, 30개에서 0.39%p(0.33–0.44) 높았다.

P2 값 단위 응답은 종료 임계 0.99에서 P2 이진 응답보다 정확도가 0.70%p(0.65–0.76) 높았고 수집 evidence가 2.17개(2.15–2.20) 적었다. 나이와 성별을 사전확률에 더하면 정확도가 이진 응답에서 0.06%p(0.03–0.08) 높았고 값 단위 응답에서 0.02%p(0.00–0.03) 낮았으며 수집 evidence는 0.13–0.15개 적었다.

하위 질문의 답을 채우는 규칙을 적용하면 test 세트에서 정확도가 P1에서 0.11%p(0.08–0.15), P2의 네 변형에서 0.10–0.14%p 낮아졌고, 수집 evidence는 다섯 방법에서 0.06–0.43개 줄었다(Supplementary Table S6).

질환별로 보면 49개 질환 가운데 33개에서 P1의 정확도가 99% 이상이었다(Supplementary Table S8). 가장 낮은 질환은 급성 부비동염으로 67.20%였고 이 질환의 정확도는 P2 이진 응답에서 67.14%, P2 값 단위 응답에서 84.36%였다. 그다음은 사르코이드증 92.96%, 심근염 93.08%였다.

질문을 하지 않는 기준선의 정확도는 가장 흔한 질환을 답할 때 6.50%, 초기 evidence만 쓸 때 25.29%였다. 223개 evidence 모두의 답을 질문 없이 주면 목록 대조는 95.93%, P1의 확률은 99.19%, P2의 확률은 이진 응답에서 99.28%, 값 단위 응답에서 99.70%였다(Supplementary Table S9).

**Table 1. Accuracy for the true disease and number of evidences collected on the test set (134,529 patients)**

| Method | Knowledge | Input at start | Answers | Accuracy, % (95% CI) | Evidence collected, mean (95% CI) | Evidence collected, median | Stopped at the question limit, % |
|---|---|---|---|---|---|---|---|
| List-based method (P1) | Public lists | Initial evidence | Yes or no | 98.44 (98.38–98.51) | 10.35 (10.31–10.39) | 9 | 3.27 |
| P2, yes-or-no answers | Training frequencies | Initial evidence | Yes or no | 98.60 (98.54–98.66) | 7.27 (7.24–7.31) | 6 | 1.75 |
| P2, yes-or-no answers, age and sex | Training frequencies | Age, sex, initial evidence | Yes or no | 98.66 (98.60–98.72) | 7.12 (7.09–7.16) | 6 | 1.69 |
| P2, answer values | Training frequencies | Initial evidence | Answer values | 99.30 (99.26–99.35) | 5.10 (5.07–5.12) | 4 | 0.41 |
| P2, answer values, age and sex | Training frequencies | Age, sex, initial evidence | Answer values | 99.29 (99.24–99.33) | 4.97 (4.95–4.99) | 4 | 0.40 |
| BED re-implementation | Public lists and training frequencies^a)^ | Initial evidence | Answer values, BED simulator | 99.47 (99.43–99.51) | 5.48 (5.45–5.50) | 5 | 0.01 |

CI, confidence interval; P1, list-based method; P2, frequency-based method; BED, Bayesian experimental design.

Evidence collected includes the initial evidence. P1 and P2 stop when the largest posterior probability reaches 0.99, when no unasked evidence has an expected information gain of at least 10^−6^ nats, or after 30 questions. BED stops when no question has a utility of at least 0.01, or after 30 questions.

^a)^The statistics file of the training patients distributed with the BED code [18].

### 3) 질문 수에 따른 정확도

Figure 1은 질문 수에 따른 정확도다. 질문 30개 뒤의 정확도는 P1 98.49%, P2 이진 응답 98.88%, P2 값 단위 응답 99.63%, BED 재구현 99.71%였다. 정확도가 95%에 처음 이르는 질문 수는 P1 17개, P2 이진 응답 11개, P2 값 단위 응답 6개, BED 재구현 8개였다. P1의 질문 선택만 바꾸면 질문 30개 뒤의 정확도가 무작위 질문에서 88.45%, 빈도순 질문에서 83.57%였다(Supplementary Table S10).

**Figure 1.** Accuracy for the true disease on the test set by number of questions asked after the initial evidence. P1 and P2 ask exactly the given number of questions without the stop conditions. BED asks up to the given number and asks no further question once no question has a positive utility. The P2 variants shown do not use age and sex. Supplementary Table S10 gives the plotted values at 0 to 6, 8, 10, 15, 20, 25 and 30 questions. P1, list-based method; P2, frequency-based method; BED, Bayesian experimental design.

![Figure 1](figures/figure1_accuracy_by_questions.png)

### 4) BED 재구현과 응답 규칙

validation 세트에서 BED 코드는 정확도 99.442%와 수집 evidence 5.472개를, 재구현은 99.442%와 5.476개를 냈다. test 세트에서 재구현의 정확도는 99.47%(99.43–99.51), 수집 evidence는 5.48개(5.45–5.50)였다. CASANDE 논문이 보고한 BED의 값은 99.47%와 5.47개다 [8]. CASANDE 논문의 BED 보고값 가운데 Supplementary Table S4에 함께 실은 세 지표도 재구현의 값과 같았다.

BED 재구현이 test 세트에서 종료할 때까지 물은 범주형과 다중선택 질문은 315,692개였다. 이 가운데 193,028개는 공식 규칙으로 "아니오"였고 그 가운데 60,261개에 BED의 시뮬레이터는 양성으로 답했다. 이 답은 모두 기본값이 기록된 evidence를 물은 질문에서 나왔다. 이 수는 기록된 기본값을 양성으로 답한 경우만 센 것이고, Supplementary Methods 3의 다른 차이는 세지 않았다. 이 양성 답을 한 번 이상 받은 환자는 52,404명으로 test 세트의 38.95%였다.

같은 환자에서 P2 값 단위 응답과 비교하면 BED 재구현은 정확도가 0.16%p(0.12–0.21) 높았고 수집 evidence가 0.38개(0.36–0.40) 많았다. 질문 수의 상한을 맞춰 비교하면 질문 5개에서는 P2 값 단위 응답이 6.25%p, 10개에서는 0.71%p 높았고 20개에서는 BED 재구현이 0.09%p, 30개에서는 0.08%p 높았다(Supplementary Table S6).

BED에 공식 규칙의 답을 주면 정확도와 수집 evidence가 "아니오"를 넣는 방법에 따라 달라졌다(Supplementary Table S11). test 세트에서 기본값의 비율을 쓰면 99.23%와 5.60개, 이 비율을 질문의 효용에도 쓰면 99.22%와 5.11개, "아니오"에서 정보를 얻지 않으면 99.57%와 7.13개였다. BED의 시뮬레이터로 얻은 99.47%와 같은 환자에서 비교한 정확도 차이는 각각 −0.24%p(−0.27 to −0.20), −0.25%p(−0.28 to −0.21), +0.10%p(0.08–0.13)였다. BED의 음성 답 식을 그대로 쓰면 63.17%와 7.06개였다.

종료 조건을 바꾸면 BED와 P2의 차이도 달라졌다(Supplementary Table S11). test 세트에서 P2 값 단위 응답을 BED와 같은 기대 정보이득 0.01 nats 기준에서 멈추게 하면 정확도와 수집 evidence가 99.42%와 5.15개였고, BED 재구현과의 정확도 차이는 0.16%p에서 0.05%p(0.01–0.08)로 줄었다. BED를 사후확률 0.99에서 멈추게 하면 정확도가 98.43%로 1.04%p 낮아졌다. 기록 여부를 함께 받는 P2 기록 포함 응답을 같은 기대 정보이득 기준에서 멈추게 하면 99.58%와 4.77개로, BED 재구현보다 정확도가 0.11%p(0.09–0.13) 높고 수집 evidence가 0.71개(0.70–0.72) 적었다.

기록 여부의 효과는 validation 세트의 P2에서 쟀다(Supplementary Table S12). 기록 여부를 함께 받는 P2 기록 포함 응답은 P2 값 단위 응답보다 정확도가 0.10%p(0.06–0.14) 높았고 수집 evidence가 0.30개(0.29–0.31) 적어, 99.36%와 4.79개였다.

### 5) 목록 밖 양성 evidence를 넣은 시험

Table 3은 정답 질환의 목록 밖 양성 evidence를 넣은 결과다. P1의 정확도는 1개를 넣으면 98.44%에서 96.15%로, 3개를 넣으면 91.69%로 낮아졌다. 수집 evidence가 평균 10개 안팎이므로 넣은 evidence를 묻지 않고 끝나는 환자가 많았다. 1개를 넣었을 때 이를 물은 환자는 4,004명(2.98%)이었고 이 환자의 정확도는 95.79%에서 18.72%로 떨어졌다.

P2도 넣은 evidence를 물은 환자에서는 정확도가 비슷하게 떨어졌다. 1개를 넣었을 때 이진 응답에서 96.48%가 17.98%로, 값 단위 응답에서 98.95%가 17.35%로 낮아졌다. 다만 질문이 적어 넣은 evidence를 물은 환자가 각각 1.48%와 0.64%였고, 전체 정확도의 하락은 1.16%p와 0.52%p로 P1의 2.29%p보다 작았다.

P1의 ε를 10⁻²로 바꾸면 1개를 넣었을 때 전체 정확도는 97.71%, 넣은 evidence를 물은 환자의 정확도는 83.16%였다. 두 ε에서 모두 넣은 evidence를 물은 2,935명에서 비교하면 넣은 뒤의 정확도는 ε 10⁻⁴에서 13.09%, 10⁻²에서 77.08%였다. 넣지 않은 기록에서는 ε 10⁻²의 정확도가 98.16%로 ε 10⁻⁴보다 0.28%p 낮았고 수집 evidence가 3.10개 많았다.

**Table 3. Accuracy on the test set after adding positive evidences outside the list of the true disease (134,529 patients)**

| Method | Evidences added | Accuracy, all patients, % (95% CI) | Difference from no added evidence, percentage points (95% CI) | Patients asked about an added evidence, n (%) | Accuracy of these patients before adding, % | Accuracy of these patients after adding, % (95% CI) |
|---|---|---|---|---|---|---|
| List-based method (P1) | 0 | 98.44 (98.38–98.51) | – | – | – | – |
|  | 1 | 96.15 (96.05–96.25) | −2.29 (−2.37 to −2.21) | 4,004 (2.98) | 95.79 | 18.72 (17.54–19.95) |
|  | 3 | 91.69 (91.54–91.84) | −6.75 (−6.89 to −6.61) | 11,486 (8.54) | 96.06 | 16.99 (16.31–17.69) |
| P1 with ε = 10^−2^ | 0 | 98.16 (98.09–98.23) | – | – | – | – |
|  | 1 | 97.71 (97.63–97.79) | −0.45 (−0.49 to −0.42) | 4,822 (3.58) | 95.84 | 83.16 (82.07–84.19) |
|  | 3 | 96.55 (96.45–96.65) | −1.61 (−1.67 to −1.54) | 13,727 (10.20) | 95.95 | 80.20 (79.52–80.86) |
| P2, yes-or-no answers | 0 | 98.60 (98.54–98.66) | – | – | – | – |
|  | 1 | 97.44 (97.36–97.53) | −1.16 (−1.22 to −1.10) | 1,986 (1.48) | 96.48 | 17.98 (16.35–19.73) |
|  | 3 | 95.07 (94.95–95.18) | −3.54 (−3.63 to −3.44) | 5,911 (4.39) | 97.04 | 16.58 (15.65–17.55) |
| P2, answer values | 0 | 99.30 (99.26–99.35) | – | – | – | – |
|  | 1 | 98.78 (98.72–98.84) | −0.52 (−0.56 to −0.48) | 859 (0.64) | 98.95 | 17.35 (14.96–20.02) |
|  | 3 | 97.71 (97.63–97.79) | −1.59 (−1.66 to −1.52) | 2,610 (1.94) | 98.97 | 17.01 (15.62–18.50) |

CI, confidence interval; P1, list-based method; P2, frequency-based method. ε, probability of “yes” for an evidence outside the list; P1 uses 10^−4^.

The added evidences are yes-or-no evidences drawn at random for each patient. The patients asked about an added evidence differ between the methods, and are the same with and without the added evidences.

### 6) 요소 분석과 목록 대조 결과에 따른 정확도

Table 2는 validation 세트에서 P1의 요소를 하나씩 바꾼 결과다. 답 가운데 "예"만 반영하면 정확도가 86.64%였고 "아니오"만 반영하면 57.94%였다. 초기 evidence만 쓴 정확도는 25.22%였다(Supplementary Table S9). ε를 10⁻²에서 10⁻⁹까지 바꾸면 정확도는 98.17–98.42%였고 ε가 0.1이면 94.95%였다. 질문 선택을 바꾸면 정확도가 83.30–91.11%였다. 하위 질문을 상위 질문이 "예"일 때만 물으면 정확도가 0.24%p 높았고 하위 질문을 묻지 않으면 0.20%p 높았으며 답을 채우는 규칙을 적용하면 0.10%p 낮았다. 사전확률을 train 세트의 질환 빈도로 바꾸면 정확도가 0.25%p 낮았다.

validation 세트에서 목록 대조로 정답이 하나로 정해지는 환자는 122,321명(92.35%), 정해지지 않는 환자는 10,127명(7.65%)이었다. P1의 정확도는 정답이 하나로 정해지는 환자에서 99.30%, 정해지지 않는 환자에서 87.76%였고 P1이 잃은 점수의 59.28%가 정해지지 않는 환자에서 나왔다. 나머지 40.72%는 정답이 하나로 정해지는 환자에서 나왔고, P1이 잃은 점수의 37.1%는 정답이 하나로 정해지는 환자 가운데 질문 30개에 이른 1,513명(1.24%)에서, 3.6%는 그 전에 멈춘 120,808명에서 나왔다(Supplementary Table S13). 정답이 하나로 정해지지 않는 환자에서 P1이 다른 질환을 1위로 답한 1,261명 가운데 618명은 급성 부비동염을 만성 부비동염으로 답했다. 정답이 하나로 정해지지 않는 환자에서 정확도는 P2 이진 응답 90.45%, P2 값 단위 응답 95.61%였고 정해지는 환자에서는 각각 99.25%와 99.57%였다(Supplementary Table S14).

**Table 2. Component analysis of the list-based method on the validation set (132,448 patients)**

| Changed component | Accuracy, % (95% CI) | Difference from P1, percentage points (95% CI) | Evidence collected, mean |
|---|---|---|---|
| List-based method (P1) | 98.42 (98.35–98.49) | – | 10.39 |
| *Answers used* |  |  |  |
| Only “yes” answers to questions | 86.64 (86.45–86.82) | −11.78 (−11.93 to −11.63) | 14.23 |
| Only “no” answers to questions | 57.94 (57.68–58.21) | −40.48 (−40.73 to −40.23) | 26.36 |
| *Probability of “yes” for an evidence outside the list, ε* |  |  |  |
| ε = 0.1 | 94.95 (94.83–95.07) | −3.47 (−3.56 to −3.37) | 23.24 |
| ε = 10^−2^ | 98.17 (98.09–98.24) | −0.25 (−0.29 to −0.22) | 13.49 |
| ε = 10^−3^ | 98.41 (98.34–98.47) | −0.01 (−0.03 to 0.00) | 11.71 |
| ε = 10^−6^ | 98.41 (98.34–98.48) | −0.01 (−0.02 to 0.00) | 10.37 |
| ε = 10^−9^ | 98.37 (98.30–98.43) | −0.06 (−0.08 to −0.04) | 9.90 |
| *Question selection* |  |  |  |
| Evidence on the most candidate lists | 91.11 (90.95–91.26) | −7.31 (−7.45 to −7.18) | 20.26 |
| Random questions^a)^ | 88.46 (88.37–88.52) | −9.96 (−10.05 to −9.90) | 14.83 |
| Frequency-ordered questions | 83.30 (83.10–83.50) | −15.12 (−15.29 to −14.93) | 22.31 |
| *Sub-questions* |  |  |  |
| Sub-question answers filled in | 98.32 (98.25–98.39) | −0.10 (−0.13 to −0.06) | 9.96 |
| Asked only after “yes” to the parent question | 98.67 (98.60–98.73) | +0.24 (+0.21 to +0.28) | 10.30 |
| Never asked | 98.62 (98.56–98.68) | +0.20 (+0.17 to +0.24) | 10.36 |
| *Prior probability* |  |  |  |
| Disease frequencies of the training set | 98.17 (98.10–98.24) | −0.25 (−0.30 to −0.21) | 10.18 |

CI, confidence interval; P1, list-based method; α, probability of “yes” for an evidence on the list; ε, probability of “yes” for an evidence outside the list. P1 uses α = 0.5 and ε = 10^−4^.

Each row changes one component of P1 and keeps the others. Differences were computed before rounding.

^a)^Mean of five random orders; the range over the five orders is shown in place of the CI.

### 7) 문헌 보고값과의 비교

Table 4는 DDXPlus에서 보고된 값과 평가 조건이다. test 세트 전체에서 초기 evidence 뒤 최대 30개 질문으로 평가한 연구에서, 정답 질환으로 학습한 모형의 정확도는 91.81–99.21%, 평균 수집 evidence 수는 6.73–19.53개로 보고되었다 [5,8]. 이 모형들은 train 환자로 학습하며 Diaformer를 뺀 세 모형은 나이와 성별도 입력으로 받는다. CASANDE 논문은 이 값들을 세 번 실행한 평균으로 보고했고 함께 적은 95% 신뢰구간 값은 정확도에서 0.54–1.95%p였다 [8]. 응답 방식은 연구마다 달랐다. 공개 목록만 쓰는 대화형 기준선은 1,000명과 질문 상한 10에서 39.6–60.4%로 보고되었다 [16]. LLM을 쓴 연구는 평가한 환자 수와 질문 상한이 공식 규칙과 달랐다. test 세트 전체에서 P1의 정확도는 질문 10개 뒤 85.78%, 15개 뒤 93.44%였다(Supplementary Table S10). LLM을 쓴 연구 가운데 MoBayes, MEDDxAgent, StreamBench는 시작 입력과 응답 방식도 달랐다 [10,13,14,20].

**Table 4. Results reported on DDXPlus and their evaluation conditions**

| Study | Knowledge used | Patients evaluated | Input at start | Answers | Question limit | Accuracy, % | Evidence collected, mean^a)^ |
|---|---|---|---|---|---|---|---|
| *Whole test set, up to 30 questions after the initial evidence* |  |  |  |  |  |  |  |
| AARLC [6]^b)^ | Training patients | 134,529 | Age, sex, initial evidence | Patient record with values | 30 | 99.21 | 6.73 |
| BASD [5,7]^b)^ | Training patients | 134,529 | Age, sex, initial evidence | Patient record with values | 30 | 97.15 | 17.99 |
| Diaformer [9]^c)^ | Training patients | 134,529 | Initial evidence | Patient record with values | 30 | 91.81 | 18.45 |
| CASANDE [8]^c)^ | Training patients | 134,529 | Age, sex, initial evidence | Patient record with values, sub-question answers filled in | 30 | 98.8 | 19.53 |
| BED [17]^c)^ | Public lists and training frequencies | 134,529 | Initial evidence | BED simulator | 30 | 99.47 | 5.47 |
| This study, list-based method (P1) | Public lists | 134,529 | Initial evidence | Patient record, yes or no | 30 | 98.44 | 10.35 |
| This study, P2, answer values, age and sex | Training frequencies | 134,529 | Age, sex, initial evidence | Patient record with values | 30 | 99.29 | 4.97 |
| This study, BED re-implementation | Public lists and training frequencies | 134,529 | Initial evidence | BED simulator | 30 | 99.47 | 5.48 |
| *Other conditions* |  |  |  |  |  |  |  |
| COTCAgent [16]^d)^ | Public lists | 1,000 | Initial evidence | Patient record, yes or no | 10 | 39.6–60.4 | 6.65–7.80 |
| CaRDI [14]^e)^ | Training frequencies and an LLM prior | 490 | Age, sex, initial evidence | Patient record with values | 10 | 96.12–96.69 | 4.54–4.64 |
| MoBayes [13]^f)^ | Training frequencies and an LLM | 100 | Chief complaint | LLM patient simulators | NR | 81–82 | NR |
| MEDDxAgent [10]^g)^ | LLM with retrieval and example patients | 100 | Age, sex, chief complaint | LLM patient simulator | 15 | 86 | NR |
| StreamBench [20]^h)^ | LLM | 1,764 | Full patient record | None | 0 | 70.64–92.01 | NA |

AARLC, adaptive alignment of reinforcement learning and classification; BASD, baseline automatic symptom detection; BED, Bayesian experimental design; P1, list-based method; P2, frequency-based method; LLM, large language model; NR, not reported; NA, not applicable.

^a)^Including the initial evidence.

^b)^Model trained to predict the true disease; values from Table 3 of the DDXPlus paper [5].

^c)^Model trained to predict the true disease, and BED; values from Table 1 of the CASANDE paper [8].

^d)^Two baselines re-implemented in that paper that score diseases from the public lists without learned weights (its Table 3 and Table A4); how the 1,000 patients were drawn is not stated; the reported 5.65–6.80 questions after the initial evidence are shown with the initial evidence added.

^e)^Patients from the test set; range over three LLMs; the reported 3.54–3.64 questions after the initial evidence are shown with the initial evidence added.

^f)^The method with GPT-5.4-nano as its language module, under two patient simulators that answer in free text.

^g)^GPT-4o on the interactive task with up to 15 questions; the paper does not name the split.

^h)^Patients from the test set, 36 per disease; GPT-4o, from zero-shot prompting to the best reported method, which uses as examples its own earlier answers on test patients that feedback marked as correct.

## 4. Discussion

목록 기반 방법 P1은 공식 규칙의 test 세트 전체에서 환자의 98.44%에서 정답 질환을 맞혔다. P1은 환자 자료에서 확률을 추정하지 않았고 validation 세트에서 고른 값은 α와 ε 둘뿐이다. 아홉 후보 설정도 validation 세트에서 모두 97.72–98.42%였다. DDXPlus에서 98% 수준의 정답 질환 정확도는 학습 없이 공개 목록으로도 얻어진다. 다만 이 값은 목록만으로 나온 것이 아니다. 같은 목록을 쓰더라도 질문을 무작위로 고르면 질문 30개 뒤 88.45%였고 질문 10개에서 멈추면 85.78%였다. 98%는 공개 목록, 기대 정보이득에 따른 질문 선택, 질문 30개의 상한이 함께 만든 값이다. 이 연구가 잰 것은 1위 진단이 정답 질환인지다. P1의 감별진단 F1은 30.88%, 양성 evidence 수집 비율은 22.35%였으므로 이 결과를 감별진단 분포나 증상 수집의 성능으로 읽어서는 안 된다.

이 정확도는 세 세트의 어느 환자도 정답 질환의 목록 밖에 양성 evidence를 갖지 않는다는 성질에 기대고 있다. P1은 목록 밖 evidence에 "예"가 나오면 그 질환에 "예"의 확률 ε를 적용하는데, 목록 밖 양성 evidence를 가진 환자가 없으므로 이 규칙은 정답 질환을 지우지 않는다. 요소 분석에서 "예"만 반영하면 86.64%, "아니오"만 반영하면 57.94%여서 두 답이 모두 필요했다. 모든 답을 질문 없이 주어도 양성 evidence만 보는 목록 대조는 95.93%로, "아니오"까지 쓰는 P1의 확률을 적용한 99.19%보다 낮았다. 목록 밖 양성 evidence가 없다는 성질은 합성 자료의 생성 방식에서 온다.

이 성질을 깨면 정확도가 떨어졌다. 정답 질환의 목록 밖 양성 evidence를 하나 넣었을 때, 이를 물은 환자에서 P1의 정확도는 95.79%에서 18.72%로 낮아졌다. train 빈도와 응답의 값을 쓰는 P2에서도 이런 환자의 정확도는 17–18%였다. P2의 전체 정확도가 덜 낮아진 것은 질문이 적어 넣은 evidence를 덜 물었기 때문이다. ε를 10⁻²로 키우면 이런 환자의 정확도가 83.16%로 유지되었지만, 넣지 않은 기록에서는 정확도가 오히려 0.28%p 낮았다. 그래서 DDXPlus의 정확도만으로 설정을 고르면 목록 밖 증상에 더 약한 설정이 선택된다. 실제 환자는 동반 질환이나 주된 문제와 무관한 증상을 말할 수 있으므로, DDXPlus의 높은 대화형 정확도만으로는 실제 환자에서의 진단 능력을 판단할 수 없다.

P1이 잃은 점수는 두 경우에서 나왔다. 하나는 목록 대조로 정답이 하나로 정해지지 않는 환자로, validation 세트의 7.65%였지만 P1이 잃은 점수의 59.28%가 여기서 나왔다. 이 환자에서 P1이 다른 질환을 1위로 답한 1,261명 가운데 618명은 급성 부비동염을 만성 부비동염으로 답했다. 만성 부비동염의 목록은 급성 부비동염의 목록에 포함되므로, 양성 evidence가 모두 만성 부비동염의 목록 안에 있는 급성 부비동염 환자에게는 공개 목록에서 급성 부비동염을 가리킬 근거가 없다. 두 질환을 임상에서 가르는 증상 지속 기간은 공개 evidence에 없으므로, 이 쌍은 공개 목록으로는 구분할 수 없다. 다른 하나는 목록 대조로 정답이 정해지는데도 질문 30개 안에 그 질환에 이르지 못한 환자다. P1이 잃은 점수의 37.1%는 정답이 정해지는 환자의 1.24%인 질문 상한에 이른 환자에서 나왔다. 다만 상한을 늘리거나 모든 답을 주어 이 환자들을 다시 평가하지는 않았으므로, 이 손실이 질문 상한에서 오는지 P1의 확률에서 오는지는 나누지 않았다.

P2는 목록에 train 빈도를 더한 방법이다. train 세트에 목록 밖 양성 evidence가 없으므로 빈도 0에 목록의 정보가 그대로 들어 있다. 질문 수를 맞춘 모든 비교에서 P2 이진 응답이 P1보다 정확했고 차이는 질문 5개의 17.05%p에서 질문 30개의 0.39%p로 줄었다. 네 종료 임계에서 얻은 정확도와 수집 evidence의 쌍을 놓고 보아도, P1의 네 지점 모두에 대해 그보다 적은 evidence로 더 높은 정확도를 낸 P2 이진 응답의 지점이 있었다. 같은 종료 임계에서 정확도 차이의 부호가 임계에 따라 바뀐 것은, 손으로 정한 α와 ε에서 나온 P1의 사후확률과 빈도에서 나온 P2의 사후확률이 같은 0.99에서 같은 정답 확률을 뜻한다고 볼 근거가 없기 때문이다. 빈도의 효과는 질문이 적을수록 컸다. P1과 P2는 사전확률과 목록 안팎의 확률이 함께 다르므로, 이 차이를 어느 한 요소의 몫으로 나눌 수 없다. 응답의 값은 종료 임계 0.99에서 정확도를 0.70%p 높이고 수집 evidence를 2.17개 줄였다. 나이와 성별을 사전확률에만 더한 효과는 종료 임계 0.99에서 정확도 0.06%p 이하였다. 생성기는 나이와 성별을 evidence의 확률에도 쓰지만 [5] 이 연구는 사전확률에만 넣었다.

BED 재구현은 BED 코드의 결과와 보고값을 재현했다. BED의 시뮬레이터는 공식 규칙과 달리 범주형과 다중선택 evidence에 기록된 기본값을 양성으로 답한다. 환자 기록에서 범주형과 다중선택 evidence는 정답 질환의 목록에 있을 때에만 기록되므로, 기본값의 양성 답은 공식 규칙의 에이전트가 받지 못하는 정보를 준다. 공식 규칙의 답을 주고 "아니오"를 공식 규칙에 맞게 확률에 넣는 세 방법에서 BED의 정확도는 99.22–99.57%로, BED의 시뮬레이터로 얻은 값보다 0.25%p 낮은 것부터 0.10%p 높은 것까지 있었다. BED의 음성 답 식을 그대로 쓰는 방법은 공식 규칙의 답에 맞지 않았다. 이 식은 train 환자에서 기본값의 비율이 높은 질환일수록 "아니오"의 확률을 낮게 주므로, 정확도가 63.17%로 떨어졌다. BED의 음성 답 식은 BED의 시뮬레이터를 전제로 한다. BED와 P2 값 단위 응답의 정확도 차이 0.16%p는 P2를 BED와 같은 기준에서 멈추게 하면 0.05%p로 줄었다. 같은 기준에서 멈춘 P2에 기록 여부까지 주면 BED보다 정확도가 높고 수집 evidence가 적었다. 두 방법의 질문 선택 기준인 효용과 기대 정보이득은 같은 양이므로, 같은 종료 조건과 같은 정보에서 BED의 정확도 우위는 남지 않았다.

문헌에서 정답 질환으로 학습한 모형의 정확도는 91.81–99.21%로 보고되었다 [5,8]. 이 모형들은 P1과 달리 응답의 값을 받고 Diaformer를 뺀 세 모형은 나이와 성별도 받는다. 보고값은 세 번 실행한 평균이고, 함께 보고된 95% 신뢰구간 값은 0.54–1.95%p였다. 입력과 응답 방식이 다르므로 이 값들로 우열을 말할 수 없다. 이 연구가 보인 것은 공개 목록만으로 이르는 정확도이고, 학습한 모형이 무엇을 배웠는지는 아니다. 공개 목록만 쓴 다른 기준선 [16]과 LLM을 쓴 연구는 평가한 환자 수, 시작 입력, 질문 상한이 달라 같은 선에서 비교할 수 없다. DDXPlus 논문이 밝혔듯이 정답 질환 정확도는 감별진단 분포를 예측하도록 학습한 모형에는 맞지 않는 지표이므로 [5], 그런 모형의 값과 섞어 비교해서는 안 된다.

DDXPlus의 대화형 결과를 보고할 때는 같은 규칙과 같은 질문 상한에서 평가한 목록 기반 기준선의 결과를 함께 적을 것을 권한다. 목록 기반 기준선이 질문 30개에서 98.44%, 질문 10개에서 85.78%에 이르므로, 이 기준선의 값이 함께 있어야 다른 에이전트의 정답 질환 정확도를 해석할 수 있다. 시뮬레이터가 기본값을 어떻게 답하는지, 하위 질문의 답을 채우는지, 종료 조건과 수집 evidence 수를 어떻게 세는지도 함께 적어야 한다. 하위 질문의 답을 채우는 규칙만으로 test 세트의 정확도가 0.10–0.14%p 달라졌고, 종료 조건을 바꾸면 BED의 정확도가 1.04%p 낮아졌다. 목록 밖 양성 evidence를 넣은 기록에서의 정확도도 함께 보고하면, 합성 자료의 성질에 기댄 정도를 알 수 있다.

이 연구에는 한계가 있다. 첫째, 합성 자료에서 얻은 결과이며 임상 적용 가능성이나 다른 에이전트에 대한 우위를 뜻하지 않는다. 둘째, 두 방법은 질환이 주어지면 evidence가 서로 독립이라고 가정하지만 하위 질문은 상위 질문에 종속된다. 요소 분석에서 하위 질문을 제한하면 정확도가 0.20–0.24%p 높았으나 이 차이가 가정의 위반에서 오는지는 재지 않았다. 셋째, 종료 임계는 0.99로 고정했다. 신뢰구간은 환자 표집의 변동만 담는다. 종료 임계를 0.9에서 0.999까지 바꿀 때 test 세트의 정확도는 P1에서 0.38%p, P2 이진 응답에서 2.07%p 달라져 신뢰구간의 폭보다 컸다. 넷째, 목록 밖 양성 evidence를 넣은 시험, 응답 규칙과 종료 조건에 관한 평가, 목록 대조 결과와 질문 상한에 따른 분석은 주 결과를 본 뒤에 설계한 탐색 분석이다. 같은 환자에서 구한 차이의 신뢰구간은 다중비교를 보정하지 않았다. 다섯째, 목록 밖 양성 evidence는 무작위로 골라 넣었으므로 실제 환자의 동반 증상 분포를 반영하지 않으며, 있는 증상을 없다고 답하는 경우는 다루지 않았다. 여섯째, 정답 감별진단은 생성기가 아닌 별도의 진단 시스템이 붙인 레이블이라 목표로 삼지 않았다. validation 세트에서 정답 감별진단 확률의 평균 70.13%가 환자의 양성 evidence를 모두 담지 못하는 목록의 질환에 놓여 있었다. 이 레이블로 계산한 감별진단 지표는 이 점을 고려해 해석해야 한다.

후속 연구에서는 공개 목록 대신 의학 문헌에서 정보추출로 질환별 목록을 만들고 같은 규칙에서 평가해 이 연구를 확장한다.

공개 목록만 쓰는 목록 기반 방법은 DDXPlus의 공식 규칙에서 기대 정보이득으로 질문을 골라 최대 30개를 물을 때 환자의 98.44%에서 정답 질환을 맞혔다. train 빈도는 같은 정확도에 이르는 질문 수를 줄였고 응답의 값은 정확도를 더 높였다. 이 정확도는 정답 질환의 목록 밖 증상이 없다는 합성 자료의 성질에 기대고 있어, 그런 증상을 하나 넣고 물은 환자에서는 18.72%로 떨어졌다. DDXPlus로 대화형 진단 에이전트를 평가할 때는 같은 조건의 목록 기반 기준선, 시뮬레이터의 응답 규칙, 목록 밖 증상을 넣었을 때의 정확도를 함께 보고할 것을 권한다.

## Data Availability

DDXPlus는 공개 자료다 [19]. 이 연구의 코드, 설정, 환자별 출력은 [공개 주소 작성 필요]에 있다.

## Acknowledgments

[저자 작성]

## Conflict of Interest Disclosure Statement

[투고 직전 작성]

## References

1. WARNER HR, TORONTO AF, VEASEY LG, STEPHENSON R. A mathematical approach to medical diagnosis. Application to congenital heart disease. JAMA. 1961 Jul 22;177:177-83. doi: 10.1001/jama.1961.03040290005002. PMID: 13783190.
2. de Dombal FT, Leaper DJ, Staniland JR, McCann AP, Horrocks JC. Computer-aided diagnosis of acute abdominal pain. Br Med J. 1972 Apr 1;2(5804):9-13. doi: 10.1136/bmj.2.5804.9. PMID: 4552594; PMCID: PMC1789017.
3. Wei Z, Liu Q, Peng B, Tou H, Chen T, Huang X, et al. Task-oriented dialogue system for automatic diagnosis. In: Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers); 2018 Jul 15-20; Melbourne, Australia. Stroudsburg (PA): Association for Computational Linguistics; 2018. p. 201-7. doi:10.18653/v1/P18-2033
4. Kao HC, Tang KF, Chang EY. Context-aware symptom checking for disease diagnosis using hierarchical reinforcement learning. Proc AAAI Conf Artif Intell. 2018;32(1):2305-13. doi:10.1609/aaai.v32i1.11902
5. Fansi Tchango A, Goel R, Wen Z, Martel J, Ghosn J. DDXPlus: a new dataset for automatic medical diagnosis. Adv Neural Inf Process Syst. 2022;35:31306-18. doi:10.52202/068431-2270
6. Yuan H, Yu S. Efficient symptom inquiring and diagnosis via adaptive alignment of reinforcement learning and classification. Artif Intell Med. 2024 Feb;148:102748. doi: 10.1016/j.artmed.2023.102748. Epub 2024 Jan 4. PMID: 38325935.
7. Luo H, Li SW, Glass J. Knowledge grounded conversational symptom detection with graph memory networks. In: Proceedings of the 3rd Clinical Natural Language Processing Workshop; 2020 Nov; Online. Stroudsburg (PA): Association for Computational Linguistics; 2020. p. 136-45. doi:10.18653/v1/2020.clinicalnlp-1.16
8. Fansi Tchango A, Goel R, Martel J, Wen Z, Marceau Caron G, Ghosn J. Towards trustworthy automatic diagnosis systems by emulating doctors' reasoning with deep reinforcement learning. Adv Neural Inf Process Syst. 2022;35:24502-15. doi:10.52202/068431-1779
9. Chen J, Li D, Chen Q, Zhou W, Liu X. Diaformer: automatic diagnosis via symptoms sequence generation. Proc AAAI Conf Artif Intell. 2022;36(4):4432-40. doi:10.1609/aaai.v36i4.20365
10. Rose DP, Hung CC, Lepri M, Alqassem I, Gashteovski K, Lawrence C. MEDDxAgent: a unified modular agent framework for explainable automatic differential diagnosis. In: Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers); 2025 Jul; Vienna, Austria. Stroudsburg (PA): Association for Computational Linguistics; 2025. p. 13803-26. doi:10.18653/v1/2025.acl-long.677
11. Gao Y, Zhou X, Li Y, Zhao Y, Liu R. MedExAgent: training LLM agents to ask, examine, and diagnose in noisy clinical environments [Preprint]. arXiv:2605.07058v1. 2026 [cited 2026 Nov 15]. Available from: https://arxiv.org/abs/2605.07058
12. Qiu P, Wu C, Liu J, Zheng Q, Liao Y, Wang H, et al. Evolving interactive diagnostic agents in a virtual clinical environment [Preprint]. arXiv:2510.24654v2. 2026 [cited 2026 Nov 15]. Available from: https://arxiv.org/abs/2510.24654
13. Kesmen Y, Elhassan F, Ma J, Stalhandske J, Chang Y, Sasu D, et al. MoBayes: a modular Bayesian framework for separating reasoning from language in conversational clinical decision support [Preprint]. arXiv:2604.20022. 2026 [cited 2026 Dec 24]. Available from: https://arxiv.org/abs/2604.20022
14. Zhou Y, Zhou H, Zhang J, Wang K, Rao Z, Wang M, et al. Beyond uncertainty reduction: calibrated planning for interactive diagnosis [Preprint]. arXiv:2608.27847v2. 2026 [cited 2026 Nov 15]. Available from: https://arxiv.org/abs/2608.27847
15. Walonoski J, Kramer M, Nichols J, Quina A, Moesel C, Hall D, Duffett C, Dube K, Gallagher T, McLachlan S. Synthea: An approach, method, and software mechanism for generating synthetic patients and the synthetic electronic health care record. J Am Med Inform Assoc. 2018 Mar 1;25(3):230-238. doi: 10.1093/jamia/ocx079. Erratum in: J Am Med Inform Assoc. 2018 Jul 1;25(7):921. doi: 10.1093/jamia/ocx147. PMID: 29025144; PMCID: PMC7651916.
16. Deng Z, Xu C, Zhong X, Huang Q. COTCAgent: preventive consultation via probabilistic chain-of-thought completion [Preprint]. arXiv:2605.15016v2. 2026 [cited 2026 Nov 15]. Available from: https://arxiv.org/abs/2605.15016
17. Guan H, Baral C. A Bayesian approach for medical inquiry and disease inference in automated differential diagnosis [Preprint]. arXiv:2110.08393v2. 2021 [cited 2026 Nov 15]. Available from: https://arxiv.org/abs/2110.08393
18. Mila - Quebec AI Institute. Casande-RL [software]. GitHub; commit 5279013 [updated 2023 May 9; cited 2026 Nov 15]. Available from: https://github.com/mila-iqia/Casande-RL
19. Fansi Tchango A, Goel R, Wen Z, Martel J, Ghosn J. DDXPlus Dataset [dataset]. Version 14. figshare; 2022. doi:10.6084/m9.figshare.20043374.v14
20. Wu CK, Tam ZR, Lin CY, Chen YN, Lee HY. StreamBench: towards benchmarking continuous improvement of language agents. Adv Neural Inf Process Syst. 2024;37:107039-63. doi:10.52202/079017-3398
21. Mila - Quebec AI Institute. ddxplus [software]. GitHub; commit 69e8cf5 [updated 2026 Nov 1; cited 2026 Nov 15]. Available from: https://github.com/mila-iqia/ddxplus
22. Lindley DV. On a measure of the information provided by an experiment. Ann Math Stat. 1956;27(4):986-1005. doi:10.1214/aoms/1177728069
23. Wilson EB. Probable inference, the law of succession, and statistical inference. J Am Stat Assoc. 1927;22(158):209-12. doi:10.1080/01621459.1927.10502953
24. Efron B. Bootstrap methods: another look at the jackknife. Ann Stat. 1979;7(1):1-26. doi:10.1214/aos/1176344552

## Supplementary Material

### Supplementary Methods

**1. 확률의 정의.** P1에서 질환 d의 목록에 evidence e가 있으면 P(예 ∣ d) = α, 없으면 ε다. P2에서 n(d)는 train 세트의 질환 d 환자 수, n(d, e)는 그 가운데 e가 양성인 환자 수, n(d, e, v)는 e에 값 v가 기록된 환자 수다. 기본값의 n(d, e, v)는 e에 기본값이 아닌 값이 기록되지 않은 환자 수로 둔다. 이진 응답 방식의 확률은 P(예 ∣ d) = (n(d, e) + 1) / (n(d) + 2)다. 값 단위 응답 방식에서 범주형 evidence는 기본값을 포함한 값 K개에 대해 P(값 v ∣ d) = (n(d, e, v) + 1) / (n(d) + K)로 두고 다중선택 evidence는 기본값이 아닌 선택지마다 P(선택 ∣ d) = (n(d, e, v) + 1) / (n(d) + 2)로 둔다. 사전확률은 P(d) = (n(d) + 1) / (N + 49)이고, N은 train 세트의 환자 수다. 나이와 성별을 쓰는 변형에서는 사전확률의 식만 나이 구간과 성별의 칸마다 적용한다. 이때 n(d)는 그 칸의 질환 d 환자 수이고 N은 그 칸의 환자 수다. evidence의 확률은 나이와 성별을 쓰지 않는 변형과 같다. 나이 구간은 1세 미만, 1–4세, 5–14세, 15–29세, 30–44세, 45–59세, 60–74세, 75세 이상이다. P2 기록 포함 응답에서는 r(d, e)를 질환 d의 train 환자 가운데 e가 값과 무관하게 기록된 환자 수로 둔다. 범주형 evidence는 기록 없음과 값 K개를 합친 K + 1개의 결과를 가지며 확률은 (수 + 1) / (n(d) + K + 1)이다. 기록 없음의 수는 n(d) − r(d, e)이고, 기본값의 수는 r(d, e)에서 기본값이 아닌 값의 수를 뺀 것이다. 다중선택 evidence는 기록 여부의 확률을 (r(d, e) + 1) / (n(d) + 2)로 두고 선택지의 확률은 값 단위 응답과 같다. 이진 evidence와 사전확률은 P2 값 단위 응답과 같다.

**2. 질문 선택과 종료.** 기대 정보이득은 현재 사후분포의 엔트로피에서, 가능한 답마다 갱신한 사후분포의 엔트로피를 그 답의 확률로 평균한 값을 뺀 것이다. 값 단위 응답 방식의 다중선택 evidence는 선택지마다 기대 정보이득을 구해 그 최댓값을 쓴다. P2 기록 포함 응답에서는 다중선택 evidence의 기록 여부에 대해서도 기대 정보이득을 구해, 선택지마다 구한 값과 함께 그 가운데 최댓값을 쓴다. 기대 정보이득의 차이가 10⁻¹² nats 이하인 evidence는 동점으로 보고, 공개 자료에 적힌 순서가 앞선 것을 묻는다. 종료 조건은 질문을 고르기 전에 판단한다.

**3. BED 재구현.** 지식은 BED 코드 [18]가 읽는 train 통계 파일이다. 이 파일의 사전확률과 질환별 비율은 train 세트 전체에서 센 값과 같고, 다중선택 evidence만 기록마다 값 하나로 세어져 있다. 이 파일에서 질환이 가진 evidence는 그 질환의 train 기록에 한 번 이상 나온 evidence이고, 범주형과 다중선택 evidence는 목록에 있으면 모두 든다. 질환별 evidence는 공개 목록에서 train 기록에 나오지 않은 이진 항목 6개를 뺀 것과 같다. BED는 초기 evidence를 가진 질환들로 후보 질환을 좁히고, 양성 답을 받을 때마다 그 evidence를 가진 질환으로 다시 좁힌다. 질환이 가지지 않은 evidence에 양성 답이 나오면 그 질환의 확률은 0이 된다. 사후분포는 사전확률에, 양성 답마다 그 답의 비율을, 음성 답마다 1에서 그 evidence의 양성 비율이나 기본값 선택지의 비율을 뺀 값을 곱해 정규화한다. 질문은 후보 질환이 가진 evidence 가운데 아직 묻지 않은 것에서 고른다. 효용은 가능한 답마다 갱신한 사후분포의 현재 사후분포에 대한 Kullback-Leibler 발산을 그 답의 확률로 평균한 값이다 [8]. 이진 evidence는 예와 아니오를, 범주형 evidence는 파일의 선택지 각각을 답으로 두고 다중선택 evidence는 선택지마다 있음과 없음으로 구한 효용의 최댓값을 쓴다. 효용의 차이가 10⁻¹⁴ 이하인 질문은 동점으로 보고 공개 자료의 순서가 앞선 것을 묻는다. 평활은 하지 않는다. 범주형과 다중선택 evidence에서 그 질환의 train 기록에 없는 선택지와, 파일의 선택지 목록에 없는 응답 값의 확률은 10⁻⁷이다.

BED의 시뮬레이터 [18]는 공식 규칙과 세 가지가 다르다. 기록된 evidence는 값과 무관하게 양성으로 답한다. 정답 질환의 통계에 있는 범주형과 다중선택 evidence는 기록에 없어도 기본값의 양성으로 답한다. 다중선택 evidence의 양성 답에는 기록의 마지막 값 하나만 싣는다. BED 코드는 기본값이 정수 0인 범주형 evidence 6개의 음성 답을 기본값 선택지로 찾지 못해, 이 답은 모든 질환에 같은 확률 1 − 10⁻⁷을 준다. 질문 수에 따른 정확도는 BED에 없는 계산이므로, 종료 조건 뒤에도 효용이 가장 큰 질문을 계속 묻게 해서 구했다. 효용이 0보다 큰 질문이 남지 않으면 더 묻지 않고, 그 뒤의 질문 수에서는 그때의 사후분포를 썼다.

**4. 비교 방법의 정의.** 목록 대조는 환자의 양성 evidence를 모두 담는 목록을 가진 질환들에 같은 확률을 준다. 무작위 질문은 초기 evidence를 포함한 지금까지의 양성 evidence 가운데 목록 밖에 있는 것이 가장 적은 질환들을 후보 질환으로 둔다. 후보 질환들의 목록에 든 evidence 가운데 아직 묻지 않은 것 하나를 균등하게 무작위로 묻고 그런 evidence가 남지 않으면 아직 묻지 않은 evidence 전체에서 고른다. 난수는 다섯 순서마다, 환자마다 따로 정했다. 빈도순 질문은 train 세트에서 양성인 환자가 많은 evidence부터 묻는다. 요소 분석에서 후보 질환들의 목록에 가장 많이 든 evidence를 묻는 방법도 같은 후보 질환을 쓴다. 빈도순 질문과 목록에 가장 많이 든 evidence를 묻는 방법은 같은 수의 evidence가 여럿이면 공개 자료의 순서가 앞선 것을 묻는다. 세 방법 모두 사후분포와 종료 조건은 P1과 같다.


**5. 정확도의 두 가지 계산.** 본문의 정확도는 정답 질환의 확률이 0.01보다 크고 1위일 때 1점을 준다. 1위가 동점이면 동점인 질환 수로 나눈 점수를 주고 확률의 상대 차이가 10⁻⁹ 이하인 질환은 동점으로 본다. 공식 코드 [21]는 49개 질환을 공개 자료의 프랑스어 질환 이름을 문자열로 정렬한 순서로 놓은 확률 벡터를 numpy로 내림차순 정렬해, 1위가 정답 질환이고 그 확률이 0.01보다 클 때 맞힌 것으로 센다. 이 순서는 공개 자료에 질환이 적힌 순서와 다르다. 정확한 동점에서 어느 질환이 1위가 되는지는 numpy의 정렬 구현이 정하며 이 연구는 Python 3.12.3과 numpy 2.5.4로 계산했다. 두 계산의 결과는 Supplementary Table S4에 있다. 두 방법을 비교할 때 한쪽 방법만 맞힌 환자 수는 동점을 공개 자료의 순서로 가른 정확도로 셌다.

**6. 그 밖의 지표.** GTPA@k는 확률이 0.01 이하인 질환을 지운 뒤 정답 질환이 상위 k개 안에 드는 비율이고, 동점은 정확도와 같게 나눈다. 감별진단 지표는 확률이 0.01 이하인 질환을 정답 감별진단과 예측 감별진단에서 모두 지운 뒤 계산했다. DDR, DDP, DDF1은 DDXPlus의 정의 [5]를 따른다. DDR과 DDP는 정답 감별진단에 대한 재현율과 정밀도를 환자마다 구해 평균한 값이고, DDF1은 환자마다 구한 두 값의 조화평균을 평균한 값이다. DSHM은 CASANDE 논문 [8]의 지표다. 환자마다 정답 감별진단에 든 중증 질환 가운데 예측 감별진단에도 든 비율과, 정답 감별진단에 없는 중증 질환 가운데 예측 감별진단에서도 빠진 비율을 구하고 두 비율의 조화평균을 환자에 걸쳐 평균한다. 정답 감별진단에 중증 질환이 없으면 앞의 비율은 0으로 둔다. 중증 질환은 공개 자료의 중증도가 1 또는 2인 질환이다. PER은 환자의 양성 evidence 가운데 수집된 evidence의 비율이며 공식 코드 [21]처럼 초기 evidence도 수집된 것으로 센다.

**Supplementary Table S1. Characteristics of the patients in the training and validation sets**

| Characteristic | Training set | Validation set |
|---|---|---|
| Patients | 1,025,602 | 132,448 |
| Age, years, median (IQR) | 39 (22–56) | 39 (22–56) |
| Female, % | 51.5 | 51.4 |
| Positive evidences per patient, median (IQR) | 13 (10–16) | 13 (10–17) |
| True disease of severity 1 (5 diseases), % | 7.8 | 7.5 |
| True disease of severity 2 (12 diseases), % | 20.3 | 20.2 |
| True disease of severity 3 (17 diseases), % | 30.2 | 29.9 |
| True disease of severity 4 (12 diseases), % | 31.0 | 31.3 |
| True disease of severity 5 (3 diseases), % | 10.7 | 11.0 |

IQR, interquartile range.

Positive evidences include the initial evidence; a categorical or multi-choice evidence recorded with its default value is not positive. Severity as given in the public data, 1 being the most severe. The test set is not described here because it was read only in the evaluation.

**Supplementary Table S2. Where the rules of the interactive evaluation are stated**

| Rule | DDXPlus paper | Code | This study |
|---|---|---|---|
| The agent starts with age, sex and one initial evidence | Section 4.2; Appendix I.1 | Casande-RL, chloe/simulator/simulator.py, lines 1517–1535 | Same |
| At most 30 questions after the initial evidence; the evidence collected counts the initial evidence | Section 4.2; Appendix H, equation 7 | Casande-RL, chloe/simulator/simulator.py, lines 1421, 2155, 2493; run_configs/config1_eng.yaml, line 24 | Same |
| A binary evidence is positive when recorded | Not stated | Casande-RL, chloe/simulator/simulator.py, lines 2023–2026 | Same |
| A categorical evidence gives its value, a multi-choice evidence all its values | Appendix I.1 (record format) | Casande-RL, chloe/simulator/simulator.py, lines 2028–2058 | Same; BED's simulator gives the last value of a multi-choice evidence |
| An evidence not recorded, or recorded with its default value, is negative | Appendix I.1 (default value) | Casande-RL, chloe/simulator/simulator.py, lines 2031–2045 | Same; BED's simulator answers a recorded default value as positive and fills in the evidences of the true disease |
| Answers to sub-questions are not filled in from other answers | Not stated | Casande-RL, chloe/simulator/simulator.py, lines 1917–1972 fill them in | Same as the official rules; the filling rule is a sensitivity analysis |
| The same question is not asked again | Not stated | Masked by the agents (Casande-RL, run_configs/config1_eng.yaml, line 59) | Same |
| Accuracy for the true disease (GTPA@1) | Section 4.3; Appendix H | Not applicable | Ties share the score; the official formula is in Supplementary Table S4 |

DDXPlus paper: reference [5]. Code: the Casande-RL repository at commit 5279013 [18], the code of the interactive agents evaluated on DDXPlus by its authors. The rules in rows 3 to 7 are stated only in this code.

**Supplementary Table S3. Candidate settings of the list-based method on the validation set**

| α | ε | Accuracy, % | Evidence collected, mean | Accuracy after 30 questions, % | Role |
|---|---|---|---|---|---|
| 0.3 | 10^−2^ | 97.80 | 16.12 | 97.80 | Candidate |
| 0.3 | 10^−3^ | 98.25 | 13.88 | 98.25 | Candidate |
| 0.3 | 10^−4^ | 98.26 | 12.47 | 98.26 | Candidate |
| 0.5 | 10^−2^ | 98.17 | 13.49 | 98.16 | Candidate |
| 0.5 | 10^−3^ | 98.41 | 11.71 | 98.44 | Candidate |
| 0.5 | 10^−4^ | 98.42 | 10.39 | 98.48 | Candidate |
| 0.7 | 10^−2^ | 97.72 | 11.97 | 97.68 | Candidate |
| 0.7 | 10^−3^ | 98.13 | 10.47 | 98.26 | Candidate |
| 0.7 | 10^−4^ | 97.90 | 9.33 | 98.31 | Candidate |
| 0.3 | 10^−5^ | 98.26 | 11.82 | 98.26 | Outside the candidates |
| 0.5 | 10^−5^ | 98.41 | 10.35 | 98.47 | Outside the candidates |
| 0.7 | 10^−5^ | 97.79 | 9.23 | 98.35 | Outside the candidates |

α, probability of “yes” for an evidence on the list; ε, probability of “yes” for an evidence outside the list.

The setting with the highest accuracy among the nine candidates was selected (α = 0.5, ε = 10^−4^). The rows outside the candidates were evaluated because the selected ε is at the end of the candidates; they were not used for the selection.

**Supplementary Table S4. Additional metrics on the test set (%)**

| Method | Accuracy | Accuracy, official code | GTPA@3 | GTPA@5 | DDR | DDP | DDF1 | DSHM | PER |
|---|---|---|---|---|---|---|---|---|---|
| List-based method (P1) | 98.44 | 98.45 | 99.41 | 99.55 | 22.36 | 98.01 | 30.88 | 11.12 | 22.35 |
| P2, yes-or-no answers | 98.60 | 98.60 | 99.25 | 99.28 | 21.88 | 98.90 | 31.04 | 10.89 | 20.29 |
| P2, yes-or-no answers, age and sex | 98.66 | 98.66 | 99.28 | 99.30 | 21.87 | 98.93 | 31.05 | 10.87 | 20.04 |
| P2, answer values | 99.30 | 99.30 | 99.58 | 99.58 | 21.58 | 99.45 | 30.92 | 10.75 | 22.77 |
| P2, answer values, age and sex | 99.29 | 99.29 | 99.56 | 99.57 | 21.58 | 99.45 | 30.91 | 10.74 | 22.56 |
| BED re-implementation | 99.47 | 99.47 | 99.75 | 99.76 | 21.65 | 99.44 | 31.01 | 10.78 | 18.62 |
| BED, reported in the CASANDE paper [8] | NR | 99.47 | NR | NR | NR | NR | 31.01 | 10.78 | 18.62 |

P1, list-based method; P2, frequency-based method; BED, Bayesian experimental design. NR, not reported.

Accuracy, official code: the accuracy as the official code computes it (Supplementary Methods 5); the accuracy reported for BED was computed by the BED code with the same rule. GTPA@k, the true disease is among the k most probable diseases after removing diseases with probability 0.01 or less, with ties shared as for accuracy. DDR and DDP, mean over patients of the recall and precision against the reference differential diagnosis; DDF1, mean over patients of their harmonic mean. DSHM, mean over patients of the harmonic mean of the rule-in and rule-out rates of severe diseases [8]. PER, share of the positive evidences of the patient that were collected, the initial evidence included.

**Supplementary Table S5. Results on two subsets of the test set**

| Method | No training patient with the same age, sex, initial evidence and recorded evidences with their values (n = 132,540): accuracy, % (95% CI) | Evidence collected, mean | StreamBench patients (n = 1,764): accuracy, % (95% CI) | Evidence collected, mean |
|---|---|---|---|---|
| List-based method (P1) | 98.42 (98.36–98.49) | 10.41 | 98.11 (97.36–98.65) | 10.19 |
| P2, yes-or-no answers | 98.58 (98.52–98.64) | 7.31 | 98.30 (97.58–98.81) | 7.21 |
| P2, yes-or-no answers, age and sex | 98.64 (98.57–98.70) | 7.18 | 98.19 (97.45–98.71) | 6.86 |
| P2, answer values | 99.29 (99.25–99.34) | 5.11 | 99.55 (99.11–99.77) | 5.20 |
| P2, answer values, age and sex | 99.28 (99.23–99.32) | 4.99 | 99.38 (98.89–99.65) | 4.92 |
| BED re-implementation | 99.46 (99.42–99.50) | 5.48 | 99.38 (98.89–99.65) | 5.36 |

CI, confidence interval; P1, list-based method; P2, frequency-based method; BED, Bayesian experimental design.

**Supplementary Table S6. Paired comparisons on the test set**

| Comparison | Factor changed | Point | Accuracy difference, percentage points (95% CI) | Difference in evidence collected (95% CI) | Patients correct in only the first / only the second method |
|---|---|---|---|---|---|
| P2, yes-or-no answers − P1 | Probabilities estimated from training frequencies (prior, in-list and off-list probabilities together) | At the stop | +0.16 (+0.09 to +0.22) | −3.08 (−3.11 to −3.05) | 1,057 / 819 |
|  |  | After 5 questions | +17.05 (+16.79 to +17.30) | – | 29,293 / 8,448 |
|  |  | After 10 questions | +8.63 (+8.44 to +8.80) | – | 14,559 / 3,550 |
|  |  | After 20 questions | +1.61 (+1.53 to +1.70) | – | 2,890 / 972 |
|  |  | After 30 questions | +0.39 (+0.33 to +0.44) | – | 1,017 / 470 |
|  |  | Stop threshold 0.9 | −1.31 (−1.41 to −1.22) | −3.18 (−3.21 to −3.15) | 1,449 / 3,190 |
|  |  | Stop threshold 0.95 | −0.55 (−0.63 to −0.47) | −3.37 (−3.40 to −3.34) | 1,215 / 1,926 |
|  |  | Stop threshold 0.999 | +0.37 (+0.32 to +0.43) | −4.34 (−4.37 to −4.29) | 1,016 / 488 |
| P2, yes-or-no answers, age and sex − P2, yes-or-no answers | Age and sex added | At the stop | +0.06 (+0.03 to +0.08) | −0.15 (−0.16 to −0.14) | 148 / 72 |
|  |  | After 5 questions | +0.63 (+0.51 to +0.75) | – | 3,791 / 2,941 |
|  |  | After 10 questions | +0.16 (+0.09 to +0.23) | – | 1,343 / 1,131 |
|  |  | After 20 questions | −0.01 (−0.05 to +0.01) | – | 205 / 224 |
|  |  | After 30 questions | +0.03 (+0.01 to +0.05) | – | 85 / 46 |
|  |  | Stop threshold 0.9 | +0.27 (+0.23 to +0.31) | −0.10 (−0.10 to −0.09) | 688 / 322 |
|  |  | Stop threshold 0.95 | +0.12 (+0.09 to +0.16) | −0.10 (−0.11 to −0.09) | 390 / 222 |
|  |  | Stop threshold 0.999 | +0.03 (+0.01 to +0.05) | −0.16 (−0.17 to −0.15) | 100 / 62 |
| P2, answer values − P2, yes-or-no answers | Answer values added | At the stop | +0.70 (+0.65 to +0.76) | −2.17 (−2.20 to −2.15) | 1,093 / 147 |
|  |  | After 5 questions | +10.39 (+10.19 to +10.58) | – | 16,316 / 2,339 |
|  |  | After 10 questions | +4.55 (+4.43 to +4.67) | – | 6,304 / 188 |
|  |  | After 20 questions | +1.20 (+1.15 to +1.26) | – | 1,667 / 47 |
|  |  | After 30 questions | +0.75 (+0.70 to +0.79) | – | 1,049 / 41 |
|  |  | Stop threshold 0.9 | +1.27 (+1.19 to +1.36) | −1.53 (−1.55 to −1.51) | 2,552 / 842 |
|  |  | Stop threshold 0.95 | +0.92 (+0.85 to +0.99) | −1.67 (−1.69 to −1.65) | 1,773 / 534 |
|  |  | Stop threshold 0.999 | +0.67 (+0.62 to +0.72) | −2.90 (−2.93 to −2.87) | 1,001 / 97 |
| P2, answer values, age and sex − P2, answer values | Age and sex added | At the stop | −0.02 (−0.03 to 0.00) | −0.13 (−0.13 to −0.12) | 50 / 72 |
|  |  | After 5 questions | −0.21 (−0.31 to −0.11) | – | 2,152 / 2,440 |
|  |  | After 10 questions | −0.01 (−0.04 to +0.02) | – | 221 / 239 |
|  |  | After 20 questions | 0.00 (−0.01 to +0.01) | – | 39 / 38 |
|  |  | After 30 questions | 0.00 (0.00 to +0.01) | – | 18 / 13 |
|  |  | Stop threshold 0.9 | +0.15 (+0.11 to +0.19) | −0.07 (−0.08 to −0.06) | 487 / 282 |
|  |  | Stop threshold 0.95 | +0.07 (+0.04 to +0.10) | −0.08 (−0.09 to −0.08) | 293 / 196 |
|  |  | Stop threshold 0.999 | −0.01 (−0.02 to 0.00) | −0.14 (−0.15 to −0.14) | 32 / 45 |
| BED re-implementation − P2, answer values | Method, knowledge, stop condition and answer rule together | At the stop | +0.16 (+0.12 to +0.21) | +0.38 (+0.36 to +0.40) | 473 / 252 |
|  |  | After 5 questions | −6.25 (−6.44 to −6.05) | – | 4,614 / 13,023 |
|  |  | After 10 questions | −0.71 (−0.78 to −0.65) | – | 584 / 1,543 |
|  |  | After 20 questions | +0.09 (+0.06 to +0.12) | – | 220 / 99 |
|  |  | After 30 questions | +0.08 (+0.06 to +0.10) | – | 167 / 61 |
| List-based method (P1), sub-question answers filled in − List-based method (P1) | Sub-question answers filled in | At the stop | −0.11 (−0.15 to −0.08) | −0.43 (−0.44 to −0.42) | 248 / 287 |
| P2, yes-or-no answers, sub-question answers filled in − P2, yes-or-no answers | Sub-question answers filled in | At the stop | −0.10 (−0.11 to −0.08) | −0.10 (−0.10 to −0.09) | 18 / 146 |
| P2, yes-or-no answers, age and sex, sub-question answers filled in − P2, yes-or-no answers, age and sex | Sub-question answers filled in | At the stop | −0.11 (−0.13 to −0.09) | −0.10 (−0.11 to −0.10) | 12 / 160 |
| P2, answer values, sub-question answers filled in − P2, answer values | Sub-question answers filled in | At the stop | −0.13 (−0.15 to −0.11) | −0.06 (−0.06 to −0.06) | 10 / 186 |
| P2, answer values, age and sex, sub-question answers filled in − P2, answer values, age and sex | Sub-question answers filled in | At the stop | −0.14 (−0.17 to −0.13) | −0.06 (−0.07 to −0.06) | 3 / 197 |

CI, confidence interval; P1, list-based method; P2, frequency-based method; BED, Bayesian experimental design.

Differences are the first method minus the second on the same patients and were computed before rounding; the stop uses the threshold 0.99 unless stated. The last column counts patients with ties broken in the listed order of the public data.

**Supplementary Table S7. Results on the test set by stop threshold**

| Method | Stop threshold | Accuracy, % (95% CI) | Evidence collected, mean (95% CI) | Stopped at the question limit, % |
|---|---|---|---|---|
| List-based method (P1) | 0.9 | 98.11 (98.03–98.18) | 9.02 (8.99–9.06) | 2.09 |
|  | 0.95 | 98.31 (98.24–98.37) | 9.61 (9.57–9.65) | 2.90 |
|  | 0.99 | 98.44 (98.38–98.51) | 10.35 (10.31–10.39) | 3.27 |
|  | 0.999 | 98.49 (98.42–98.55) | 13.25 (13.21–13.28) | 4.46 |
| P2, yes-or-no answers | 0.9 | 96.79 (96.70–96.89) | 5.84 (5.81–5.87) | 1.16 |
|  | 0.95 | 97.76 (97.68–97.84) | 6.24 (6.21–6.27) | 1.26 |
|  | 0.99 | 98.60 (98.54–98.66) | 7.27 (7.24–7.31) | 1.75 |
|  | 0.999 | 98.86 (98.80–98.91) | 8.91 (8.88–8.95) | 2.33 |
| P2, yes-or-no answers, age and sex | 0.9 | 97.06 (96.97–97.15) | 5.74 (5.72–5.77) | 1.11 |
|  | 0.95 | 97.88 (97.81–97.96) | 6.14 (6.11–6.17) | 1.27 |
|  | 0.99 | 98.66 (98.60–98.72) | 7.12 (7.09–7.16) | 1.69 |
|  | 0.999 | 98.89 (98.83–98.94) | 8.76 (8.72–8.79) | 2.25 |
| P2, answer values | 0.9 | 98.06 (97.99–98.14) | 4.32 (4.30–4.33) | 0.33 |
|  | 0.95 | 98.68 (98.62–98.74) | 4.57 (4.55–4.58) | 0.36 |
|  | 0.99 | 99.30 (99.26–99.35) | 5.10 (5.07–5.12) | 0.41 |
|  | 0.999 | 99.53 (99.49–99.57) | 6.01 (5.99–6.03) | 0.47 |
| P2, answer values, age and sex | 0.9 | 98.22 (98.14–98.29) | 4.25 (4.23–4.26) | 0.31 |
|  | 0.95 | 98.75 (98.69–98.81) | 4.48 (4.47–4.50) | 0.35 |
|  | 0.99 | 99.29 (99.24–99.33) | 4.97 (4.95–4.99) | 0.40 |
|  | 0.999 | 99.52 (99.48–99.56) | 5.87 (5.84–5.89) | 0.45 |

CI, confidence interval; P1, list-based method; P2, frequency-based method.

The main analysis uses the threshold 0.99.

**Supplementary Table S8. Accuracy for the true disease by disease on the test set**

| True disease | Severity | Patients | P1, % | P2, yes-or-no answers, % | P2, answer values, % | BED re-implementation, % |
|---|---|---|---|---|---|---|
| Acute rhinosinusitis | 4 | 1,829 | 67.20 | 67.14 | 84.36 | 83.87 |
| Sarcoidosis | 4 | 2,902 | 92.96 | 99.97 | 99.93 | 100.00 |
| Myocarditis | 2 | 1,478 | 93.08 | 97.83 | 99.32 | 99.86 |
| Acute otitis media | 4 | 3,516 | 96.36 | 98.95 | 99.86 | 99.94 |
| Chagas | 3 | 1,077 | 96.84 | 100.00 | 99.35 | 100.00 |
| PSVT | 2 | 2,443 | 97.38 | 98.53 | 97.79 | 99.63 |
| Viral pharyngitis | 4 | 8,334 | 97.47 | 98.75 | 99.93 | 99.46 |
| Ebola | 1 | 100 | 97.50 | 92.00 | 100.00 | 100.00 |
| Inguinal hernia | 3 | 2,751 | 97.59 | 97.38 | 98.22 | 97.42 |
| Pancreatic neoplasm | 3 | 2,585 | 97.86 | 96.83 | 99.50 | 98.30 |
| Unstable angina | 2 | 2,880 | 97.99 | 98.02 | 98.47 | 98.51 |
| SLE | 4 | 1,564 | 98.04 | 97.63 | 99.36 | 98.27 |
| Bronchiectasis | 3 | 2,454 | 98.88 | 99.31 | 99.31 | 99.76 |
| Acute laryngitis | 4 | 3,217 | 98.90 | 99.53 | 99.10 | 99.91 |
| Scombroid food poisoning | 2 | 2,486 | 98.91 | 100.00 | 100.00 | 100.00 |
| Cluster headache | 3 | 2,825 | 98.99 | 99.26 | 99.96 | 99.96 |
| GERD | 3 | 3,543 | 99.03 | 99.60 | 99.63 | 99.94 |
| Anemia | 4 | 6,842 | 99.08 | 99.62 | 99.63 | 100.00 |
| Croup | 2 | 344 | 99.13 | 97.97 | 97.97 | 98.84 |
| URTI | 5 | 8,743 | 99.17 | 99.15 | 99.79 | 100.00 |
| Localized edema | 4 | 3,734 | 99.17 | 100.00 | 100.00 | 100.00 |
| Bronchitis | 4 | 3,594 | 99.25 | 98.58 | 99.25 | 99.83 |
| Pericarditis | 4 | 3,095 | 99.25 | 99.55 | 99.94 | 99.94 |
| Guillain-Barré syndrome | 2 | 2,601 | 99.36 | 99.96 | 99.96 | 99.96 |
| Pulmonary embolism | 2 | 3,679 | 99.48 | 99.62 | 99.86 | 98.78 |
| Chronic rhinosinusitis | 5 | 2,747 | 99.49 | 99.89 | 99.34 | 99.96 |
| Epiglottitis | 2 | 2,364 | 99.49 | 99.75 | 100.00 | 100.00 |
| Myasthenia gravis | 3 | 2,215 | 99.52 | 99.73 | 99.73 | 99.95 |
| Influenza | 3 | 3,554 | 99.55 | 89.14 | 94.34 | 98.17 |
| Spontaneous pneumothorax | 2 | 1,343 | 99.55 | 99.03 | 99.70 | 100.00 |
| Acute dystonic reactions | 2 | 3,302 | 99.57 | 99.91 | 99.91 | 99.91 |
| Pulmonary neoplasm | 3 | 1,918 | 99.58 | 98.23 | 99.17 | 99.79 |
| Panic attack | 5 | 3,387 | 99.60 | 99.53 | 99.91 | 99.97 |
| Possible NSTEMI / STEMI | 1 | 2,911 | 99.62 | 99.86 | 99.97 | 99.93 |
| Tuberculosis | 3 | 2,080 | 99.76 | 100.00 | 100.00 | 100.00 |
| Atrial fibrillation | 3 | 2,831 | 99.79 | 99.93 | 100.00 | 100.00 |
| Pneumonia | 3 | 3,542 | 99.89 | 98.76 | 99.12 | 99.58 |
| Stable angina | 2 | 2,386 | 99.92 | 99.96 | 99.87 | 100.00 |
| HIV (initial infection) | 3 | 3,919 | 99.92 | 99.74 | 100.00 | 100.00 |
| Bronchospasm / acute asthma exacerbation | 3 | 2,222 | 99.93 | 99.41 | 99.41 | 99.59 |
| Acute COPD exacerbation / infection | 3 | 2,153 | 99.95 | 99.81 | 99.91 | 99.91 |
| Allergic sinusitis | 4 | 2,411 | 99.96 | 100.00 | 100.00 | 100.00 |
| Acute pulmonary edema | 1 | 2,598 | 100.00 | 99.92 | 99.96 | 99.96 |
| Anaphylaxis | 1 | 3,799 | 100.00 | 99.68 | 100.00 | 100.00 |
| Boerhaave | 2 | 2,083 | 100.00 | 100.00 | 99.95 | 100.00 |
| Bronchiolitis | 3 | 36 | 100.00 | 100.00 | 100.00 | 100.00 |
| Larygospasm | 1 | 785 | 100.00 | 100.00 | 100.00 | 100.00 |
| Spontaneous rib fracture | 3 | 778 | 100.00 | 99.87 | 99.87 | 99.74 |
| Whooping cough | 4 | 549 | 100.00 | 100.00 | 100.00 | 100.00 |

P1, list-based method; P2, frequency-based method; BED, Bayesian experimental design.

Sorted by the accuracy of P1. Each method at its own stop, as in Table 1. Severity as given in the public data, 1 being the most severe.

**Supplementary Table S9. Accuracy, % (95% CI), of baselines and reference values that ask no question**

| Set | Most frequent disease | Initial evidence only | List check, all answers | P1 probabilities, all answers | P2 probabilities, yes-or-no answers, all answers | P2 probabilities, answer values, all answers |
|---|---|---|---|---|---|---|
| Validation | 6.54 (6.40–6.67) | 25.22 (24.98–25.45) | 95.90 (95.79–96.00) | 99.16 (99.11–99.21) | 99.26 (99.21–99.31) | 99.67 (99.64–99.70) |
| Test | 6.50 (6.37–6.63) | 25.29 (25.06–25.53) | 95.93 (95.82–96.03) | 99.19 (99.14–99.24) | 99.28 (99.24–99.33) | 99.70 (99.67–99.73) |

CI, confidence interval; P1, list-based method.

“All answers” gives the answers to all 223 evidences without questions. P2 probabilities are those of P2 without age and sex. P2, frequency-based method.

**Supplementary Table S10. Accuracy (%) on the test set by number of questions asked after the initial evidence**

| Method | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| List-based method (P1) | 25.29 | 33.34 | 42.92 | 50.85 | 57.75 | 64.79 | 70.74 | 79.84 | 85.78 | 93.44 | 96.76 | 97.91 | 98.49 |
| P2, yes-or-no answers | 33.98 | 44.79 | 58.48 | 68.34 | 75.71 | 81.84 | 86.40 | 90.99 | 94.40 | 97.40 | 98.37 | 98.74 | 98.88 |
| P2, yes-or-no answers, age and sex | 34.77 | 46.59 | 59.29 | 68.98 | 76.51 | 82.47 | 86.73 | 92.11 | 94.56 | 97.47 | 98.35 | 98.78 | 98.91 |
| P2, answer values | 33.98 | 50.69 | 64.36 | 78.91 | 87.62 | 92.23 | 95.31 | 98.09 | 98.95 | 99.45 | 99.57 | 99.60 | 99.63 |
| P2, answer values, age and sex | 34.77 | 52.37 | 66.20 | 80.37 | 87.44 | 92.02 | 95.17 | 98.15 | 98.93 | 99.46 | 99.57 | 99.61 | 99.63 |
| BED re-implementation | 33.98 | 50.58 | 66.79 | 76.72 | 81.73 | 85.98 | 92.00 | 96.30 | 98.24 | 99.46 | 99.66 | 99.69 | 99.71 |
| P1, random questions^a)^ | 25.29 | 31.87 | 37.54 | 42.55 | 46.94 | 50.81 | 54.32 | 60.26 | 65.16 | 74.32 | 80.66 | 85.15 | 88.45 |
| P1, frequency-ordered questions | 25.29 | 30.72 | 30.72 | 30.72 | 30.72 | 30.72 | 31.18 | 41.67 | 46.93 | 58.86 | 68.16 | 77.91 | 83.57 |

P1, list-based method; P2, frequency-based method; BED, Bayesian experimental design.

P1 and P2 ask exactly the given number of questions without the stop conditions. BED asks up to the given number and asks no further question once no question has a positive utility.

^a)^Mean of five random orders.

**Supplementary Table S11. BED re-implementation under the answers of the official rules and with the stop conditions exchanged, on the test set (134,529 patients)**

| Method | Answers | Stop | Accuracy, % (95% CI) | Evidence collected, mean (95% CI) | Accuracy after 30 questions, % |
|---|---|---|---|---|---|
| BED re-implementation | BED simulator | Utility below 0.01 | 99.47 (99.43–99.51) | 5.48 (5.45–5.50) | 99.71 |
| BED re-implementation | Official; "no" with BED's negative formula | Utility below 0.01 | 63.17 (62.91–63.43) | 7.06 (7.02–7.10) | 57.26 |
| BED re-implementation | Official; "no" as the default value | Utility below 0.01 | 99.23 (99.18–99.28) | 5.60 (5.58–5.62) | 99.67 |
| BED re-implementation | Official; "no" without information | Utility below 0.01 | 99.57 (99.54–99.61) | 7.13 (7.10–7.16) | 99.65 |
| BED re-implementation | Official; "no" as the default value, utilities included | Utility below 0.01 | 99.22 (99.17–99.27) | 5.11 (5.09–5.13) | 99.67 |
| BED re-implementation | BED simulator | Posterior 0.99 | 98.43 (98.37–98.50) | 5.59 (5.56–5.61) | 99.71 |
| P2, answer values | Official | Posterior 0.99 | 99.30 (99.26–99.35) | 5.10 (5.07–5.12) | 99.63 |
| P2, answer values | Official | Information gain below 0.01 nats | 99.42 (99.38–99.46) | 5.15 (5.13–5.17) | 99.63 |
| P2, answer values and record status | Official and record status | Posterior 0.99 | 99.39 (99.34–99.43) | 4.81 (4.79–4.83) | 99.72 |
| P2, answer values and record status | Official and record status | Information gain below 0.01 nats | 99.58 (99.55–99.62) | 4.77 (4.75–4.78) | 99.72 |

| First method | Second method | Accuracy difference at the stop, percentage points (95% CI) | Difference in evidence collected (95% CI) |
|---|---|---|---|
| BED re-implementation (Official; "no" with BED's negative formula; utility below 0.01) | BED re-implementation (BED simulator; utility below 0.01) | −36.30 (−36.55 to −36.04) | +1.58 (+1.55 to +1.61) |
| BED re-implementation (Official; "no" as the default value; utility below 0.01) | BED re-implementation (BED simulator; utility below 0.01) | −0.24 (−0.27 to −0.20) | +0.13 (+0.11 to +0.14) |
| BED re-implementation (Official; "no" without information; utility below 0.01) | BED re-implementation (BED simulator; utility below 0.01) | +0.10 (+0.08 to +0.13) | +1.65 (+1.63 to +1.67) |
| BED re-implementation (Official; "no" as the default value, utilities included; utility below 0.01) | BED re-implementation (BED simulator; utility below 0.01) | −0.25 (−0.28 to −0.21) | −0.36 (−0.37 to −0.35) |
| BED re-implementation (Official; "no" with BED's negative formula; utility below 0.01) | P2, answer values (Official; posterior 0.99) | −36.13 (−36.39 to −35.89) | +1.96 (+1.92 to +2.00) |
| BED re-implementation (Official; "no" as the default value; utility below 0.01) | P2, answer values (Official; posterior 0.99) | −0.07 (−0.11 to −0.04) | +0.50 (+0.48 to +0.52) |
| BED re-implementation (Official; "no" without information; utility below 0.01) | P2, answer values (Official; posterior 0.99) | +0.27 (+0.23 to +0.31) | +2.03 (+2.00 to +2.06) |
| BED re-implementation (Official; "no" as the default value, utilities included; utility below 0.01) | P2, answer values (Official; posterior 0.99) | −0.08 (−0.12 to −0.05) | +0.01 (0.00 to +0.03) |
| BED re-implementation (BED simulator; posterior 0.99) | BED re-implementation (BED simulator; utility below 0.01) | −1.04 (−1.09 to −0.98) | +0.11 (+0.09 to +0.13) |
| BED re-implementation (BED simulator; posterior 0.99) | P2, answer values (Official; posterior 0.99) | −0.87 (−0.94 to −0.80) | +0.49 (+0.47 to +0.50) |
| BED re-implementation (BED simulator; posterior 0.99) | P2, answer values and record status (Official and record status; posterior 0.99) | −0.95 (−1.01 to −0.90) | +0.78 (+0.76 to +0.79) |
| BED re-implementation (BED simulator; utility below 0.01) | P2, answer values (Official; information gain below 0.01 nats) | +0.05 (+0.01 to +0.08) | +0.33 (+0.31 to +0.34) |
| BED re-implementation (BED simulator; utility below 0.01) | P2, answer values and record status (Official and record status; information gain below 0.01 nats) | −0.11 (−0.13 to −0.09) | +0.71 (+0.70 to +0.72) |
| BED re-implementation (Official; "no" as the default value, utilities included; utility below 0.01) | P2, answer values (Official; information gain below 0.01 nats) | −0.20 (−0.23 to −0.17) | −0.04 (−0.05 to −0.03) |

CI, confidence interval; P2, frequency-based method; BED, Bayesian experimental design.

Official answers: a binary evidence is positive when recorded, a categorical or multi-choice evidence when recorded with a value other than its default; nothing is filled in from the true disease. The first three rules differ only in the likelihood of a "no" to a categorical or multi-choice evidence: BED's own negative formula; the share of the default value in the training patients of each disease that has the evidence, and 1 for the others; or 1 for every disease. The fourth uses the second rule and also chooses questions with it. Record status: whether the patient record holds a categorical or multi-choice evidence with any value. Question choice does not depend on the stop. The lower part gives the first method minus the second on the same patients; differences were computed before rounding.

**Supplementary Table S12. Effect of the answer rule on the validation set (132,448 patients)**

| Method | Answers | Accuracy, % (95% CI) | Evidence collected, mean (95% CI) |
|---|---|---|---|
| P2, answer values | Official rules | 99.26 (99.22–99.31) | 5.10 (5.07–5.12) |
| P2, answer values with record status | Official rules, and whether the record holds a categorical or multi-choice evidence | 99.36 (99.32–99.40) | 4.79 (4.77–4.82) |
| BED re-implementation | BED simulator | 99.44 (99.40–99.48) | 5.48 (5.46–5.50) |

| Comparison | Factor changed | Point | Accuracy difference, percentage points (95% CI) | Difference in evidence collected (95% CI) | Patients correct in only the first / only the second method |
|---|---|---|---|---|---|
| P2, answer values with record status − P2, answer values | Record status added to the answers | At the stop | +0.10 (+0.06 to +0.14) | −0.30 (−0.31 to −0.29) | 397 / 267 |
|  |  | After 5 questions | +1.84 (+1.74 to +1.94) | – | 3,792 / 1,354 |
|  |  | After 10 questions | +0.33 (+0.29 to +0.36) | – | 559 / 128 |
|  |  | After 20 questions | +0.12 (+0.10 to +0.14) | – | 165 / 7 |
|  |  | After 30 questions | +0.07 (+0.06 to +0.08) | – | 93 / 1 |
|  |  | Stop threshold 0.9 | +0.15 (+0.10 to +0.21) | −0.23 (−0.23 to −0.22) | 885 / 682 |
|  |  | Stop threshold 0.95 | +0.28 (+0.23 to +0.33) | −0.22 (−0.22 to −0.21) | 777 / 406 |
|  |  | Stop threshold 0.999 | +0.09 (+0.06 to +0.11) | −0.51 (−0.52 to −0.50) | 193 / 78 |
| BED re-implementation − P2, answer values with record status | BED and the rest of its simulator | At the stop | +0.08 (+0.05 to +0.11) | +0.68 (+0.66 to +0.70) | 250 / 143 |
|  |  | After 5 questions | −8.05 (−8.23 to −7.86) | – | 2,965 / 13,627 |
|  |  | After 10 questions | −1.07 (−1.13 to −1.01) | – | 144 / 1,559 |
|  |  | After 20 questions | −0.06 (−0.08 to −0.04) | – | 29 / 107 |
|  |  | After 30 questions | −0.02 (−0.03 to −0.01) | – | 32 / 57 |
| BED re-implementation − P2, answer values | Method, knowledge, stop condition and answer rule together | At the stop | +0.18 (+0.14 to +0.22) | +0.38 (+0.36 to +0.40) | 479 / 242 |
|  |  | After 5 questions | −6.21 (−6.41 to −6.02) | – | 4,612 / 12,836 |
|  |  | After 10 questions | −0.74 (−0.81 to −0.68) | – | 503 / 1,487 |
|  |  | After 20 questions | +0.06 (+0.04 to +0.08) | – | 188 / 108 |
|  |  | After 30 questions | +0.05 (+0.03 to +0.07) | – | 123 / 56 |

CI, confidence interval; P2, frequency-based method; BED, Bayesian experimental design.

Record status: whether the patient record holds the evidence with any value, the default value included. The lower part gives the first method minus the second on the same patients; the stop uses the threshold 0.99 unless stated. Differences were computed before rounding. The last column counts patients with ties broken in the listed order of the public data.

**Supplementary Table S13. Where the score is lost on the validation set**

| Lists single out the true disease | Episode ended | P1: patients / share of lost score, % | P2, yes-or-no answers | P2, answer values |
|---|---|---|---|---|
| Singled out | Before the limit | 120,808 / 3.6 | 122,059 / 39.6 | 122,281 / 50.8 |
| Singled out | At the limit | 1,513 / 37.1 | 262 / 9.1 | 40 / 3.6 |
| Not singled out | Before the limit | 7,268 / 34.2 | 8,113 / 27.0 | 9,629 / 28.3 |
| Not singled out | At the limit | 2,859 / 25.1 | 2,014 / 24.4 | 498 / 17.3 |

| Lists single out the true disease | True disease | Disease ranked first by P1 | Patients |
|---|---|---|---|
| Singled out | Sarcoidosis | Cluster headache | 91 |
| Singled out | Sarcoidosis | Spontaneous pneumothorax | 69 |
| Singled out | Acute otitis media | Cluster headache | 60 |
| Singled out | Sarcoidosis | Boerhaave | 47 |
| Singled out | Inguinal hernia | Cluster headache | 40 |
| Not singled out | Acute rhinosinusitis | Chronic rhinosinusitis | 618 |
| Not singled out | Viral pharyngitis | Acute laryngitis | 91 |
| Not singled out | Myocarditis | Pericarditis | 89 |
| Not singled out | Acute otitis media | Cluster headache | 68 |
| Not singled out | URTI | Viral pharyngitis | 59 |

P1, list-based method; P2, frequency-based method; BED, Bayesian experimental design.

Episode ended at the limit: 30 questions were asked after the initial evidence. Lost score: the sum over patients of 1 minus the accuracy score. The lower part gives the five most frequent pairs of true disease and the disease P1 ranks first, among patients P1 ranks wrongly first, with ties broken in the listed order of the public data.

P1 ranked a wrong disease first in 857 patients singled out by the lists and 1,261 patients not singled out.

**Supplementary Table S14. Accuracy on the validation set by whether the public lists single out the true disease**

| Method | Singled out (n = 122,321): accuracy, % (95% CI) | Evidence collected, mean | Not singled out (n = 10,127): accuracy, % (95% CI) | Evidence collected, mean | Share of the lost score in patients not singled out, % |
|---|---|---|---|---|---|
| List-based method (P1) | 99.30 (99.26–99.35) | 9.45 | 87.76 (87.11–88.39) | 21.75 | 59.28 |
| P2, yes-or-no answers | 99.25 (99.20–99.30) | 6.30 | 90.45 (89.86–91.01) | 19.34 | 51.35 |
| P2, answer values | 99.57 (99.53–99.60) | 4.48 | 95.61 (95.19–95.99) | 12.50 | 45.59 |
| P2, answer values with record status | 99.66 (99.63–99.69) | 4.14 | 95.72 (95.31–96.10) | 12.74 | 51.18 |
| BED re-implementation | 99.76 (99.73–99.79) | 5.27 | 95.60 (95.18–95.98) | 7.97 | 60.35 |

CI, confidence interval; P1, list-based method; P2, frequency-based method; BED, Bayesian experimental design.

Singled out: the true disease is the only disease whose list holds every positive evidence of the patient. Lost score: the sum over patients of 1 minus the accuracy score.

---

*작성 메모(본문 아님)*

- 제목과 초록은 저자가 원고 전체를 검토한 뒤 정한다. 영문 원제("How much of DDXPlus does its public knowledge base solve?")는 10단어라 '10단어 미만' 규정을 넘고, 본문은 공개된 질환별 목록을 '공개 목록'이라 부른다. "Solve"는 잰 것(1위 진단의 정답 여부)보다 넓게 읽히므로, 영문 제목을 "Do DDXPlus Public Lists Alone Identify the True Disease?"(9단어)로 바꿔 두었다. 다른 후보: "Public Disease Lists Solve Most of the DDXPlus Benchmark". DDXPlus가 약어 금지 규정에 걸리는지는 투고 규정으로 확인한다.
- 영문 초록 초안: DDXPlus, a benchmark of synthetic patients for interactive differential diagnosis, publishes the symptoms and antecedents of each of 49 diseases as lists without probabilities. We measured how accurately these lists alone identify the true disease. An agent receives age, sex and one initial evidence and may ask up to 30 questions. We evaluated a Bayesian method that uses only the lists and chooses questions by expected information gain, a method adding training frequencies, and a re-implemented Bayesian experimental design baseline (BED). Settings chosen on the validation set were tested on 134,529 patients. No patient in any set had a positive evidence outside the list of the true disease. The list-based method identified the true disease in 98.44% of patients (95% confidence interval, 98.38–98.51) after collecting 10.35 evidences on average. With the same lists, random questions gave 88.45%. Training frequencies with answer values gave 99.30%. BED reproduced its reported 99.47%, using a simulator that answers recorded default values positively; with the official answers entered consistently it gave 99.22–99.57%. We then added one positive evidence outside the list of the true disease to each record. Among the 2.98% of patients asked about it, the accuracy of the list-based method fell from 95.79% to 18.72%. Public lists alone reach high accuracy, but this rests on a property of the synthetic data and does not indicate diagnostic performance in real patients. Interactive results should be reported with a list-based baseline, the simulator's answer rules and the accuracy after adding evidences outside the lists.
- 표와 그림의 제목과 각주는 투고 규정에 따라 영문으로 썼다. 원고는 `sections/`의 원문에서 `python3 tools/build_ms.py`로 만든다. 표와 그림은 같은 도구가 평가 산출물(`paper1/outputs/v3/`)에서 만들고, Word 파일은 `tools/build_docx.py`가 만든다.
- 남은 항목: 자료와 코드의 공개 주소, Acknowledgments, 이해상충, 윤리 문장의 정확한 문구(투고 규정과 기관 확인), Supplementary Table S10이 Figure 1의 값을 담는 것이 규정에 맞는지.
- 프리프린트 인용(BED, MedExAgent, DiagGym, COTCAgent, CaRDI)은 투고 직전에 출판 여부를 다시 확인한다. ACL 학회집의 출판지는 ACL Anthology에서 확인한다.
