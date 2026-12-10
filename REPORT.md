# REPORT — mini GPT LLM 구현



## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302| 3| 이민호, 이정욱, 유재성| 각자 개념 공부 및 코드 구현 후 코어 타임에 의견 공유 및 리뷰|

---

## 1. 전체 흐름


```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (2, 8) / (2, 8)
-> tok_emb + pos_emb                         (2, 8, 64)
-> causal multi-head self-attention          (2, 4, 8, 8) -> (2, 8, 64)
-> TransformerBlock x N                      (2, 8, 64)
-> final_norm -> out_head                    (2, 8, 300)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (2, 2)
```
<img width="1630" height="965" alt="image" src="https://github.com/user-attachments/assets/654966ef-6094-45db-9b14-701805351f2b" />



---

## 2. 핵심 구현

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

텍스트를 UTF-8 바이트로 변환하고, 가장 빈번한 인접 토큰 쌍을 새 토큰으로 병합.<br/> 병합은 왼쪽부터 겹치지 않게 수행하며, 새 토큰은 두 토큰의 바이트를 이어 붙여 정의.<br/> 
인코딩에도 학습한 병합 순서를 적용해 반복되는 바이트 패턴을 하나의 토큰으로 표현.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

토큰 시퀀스를 슬라이딩 윈도로 잘라 입력과 한 칸 뒤의 정답을 구성.<br/> 
두 텐서의 형태는 모두 `(B, T)`이며, 각 입력 위치가 다음 토큰의 정답과 대응하도록 마지막 정답까지 존재하는 구간만 사용.<br/> 
토큰 임베딩에 위치 임베딩을 더해 토큰의 종류와 순서를 함께 표현.

### 2.3 Attention (single-head, causal multi-head)

Q·K의 내적으로 참고 점수를 구하고 head 차원의 제곱근으로 나눈 뒤, 참고할 토큰 축에 softmax를 적용. 이 가중치로 V를 합산해 문맥 표현 생성.

Causal mask는 미래 위치의 점수를 softmax 전에 `−∞`로 바꿔 미래 토큰을 참고하지 못하게 하고, 현재 위치를 포함한 과거 토큰은 허용.<br/> 
Multi-head는 Q·K·V를 `(B, H, T, D)`로 나누어 계산한 뒤, 헤드별 결과를 결합하고 출력 선형 변환을 적용.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

LayerNorm은 토큰별 feature 축을 정규화한다. FFN은 차원을 4배로 확장한 뒤 GELU와 선형 변환으로 원래 크기로 되돌림.<br/>
TransformerBlock은 정규화 후 attention·FFN을 적용하는 pre-LN 구조이며, 각 하위 층의 출력에 입력을 더하는 잔차 연결을 사용.

GPT는 토큰·위치 임베딩을 여러 블록과 최종 정규화에 통과시킨 뒤, `out_head`로 어휘별 로짓 `(B, T, V)`을 출력<br/>
학습에서는 로짓과 정답을 각각 `(B×T, V)`, `(B×T,)`로 펼쳐 모든 위치의 교차 엔트로피를 계산. 이때 softmax를 별도로 적용하지 않고 로짓을 전달.

생성에서는 최근 `context_size`개 토큰을 입력하고, 마지막 위치에서 로짓이 가장 큰 토큰을 선택.<br/> 선택한 토큰을 입력 뒤에 붙여 다시 예측하는 과정을 반복함.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

사전학습 모델의 어휘 예측 헤드를 분류용 Linear로 교체하고, 마지막 TransformerBlock·final_norm·분류 헤드만 학습.<br/> 
사전학습한 문맥 표현을 재사용하면서 감성 정답에 맞게 조정하는 방식.<br/>

Causal attention에서 문장 전체를 참고할 수 있는 마지막 non-pad 위치의 로짓을 분류에 사용.<br/> 
오른쪽 패딩을 전제로 `non-pad 토큰 수 − 1`로 위치를 구하고, 전부 패딩인 샘플은 실습 조건에 따라 위치 0을 사용.<br/> 
샘플별 위치를 선택해 `(B, T, num_classes)`를 `(B, num_classes)`로 줄인 뒤, 문장별 감성 정답과 비교.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): 84 passed
- 초기 loss와 `ln(vocab_size)` 비교: 5.861 vs 5.704
- tiny-batch overfit: 초기 loss 5.718 -> 최종 loss 0.0030 (200 step)
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
<img width="1700" height="925" alt="image" src="https://github.com/user-attachments/assets/6d6c3363-5990-4b9e-814b-1a009db09a6f" />

---

## 4. 규모별 실행

### 4.1 사전학습 결과

Smoke·Light·Basic에서 다음 토큰 예측 학습을 완료. 아래 손실은 첫 평가와 마지막 기록의 값이며, step은 전체 학습 횟수.

| 규모 | vocab | context | parameter 수 | step | 완료/계획 epoch | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 1/1 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1,000 | 64 | 660,224 | 800 | 5/5 | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 3,000 | 128 | 2,954,112 | 784 | 2/2 | 8.156 → 6.759 | 8.162 → 6.805 |

- 실행 환경: 로컬 CPU에서 실행

<img alt="규모별 사전학습 손실" src="assets/report/section4-1-trimmed.png" />

모든 규모에서 훈련·검증 손실이 감소함을 확인.

### 4.2 Basic 규모 다음 토큰 생성 예시

- 모델: Basic, 사전학습 2에포크 완료 (`data/basic_ckpt.pth`)
- Prompt: `이 영화는`
- 생성 방식: 최근 128토큰을 입력해 마지막 위치에서 로짓이 가장 큰 토큰을 선택하는 Greedy 방식을 50회 반복.

<img width="2000" height="214" alt="image" src="https://github.com/user-attachments/assets/b81a2e14-c8e9-472e-8533-4987762a7b72" /><br/>

문장 형태의 표현이 일부 나타났지만, 부자연스러운 단어 조합과 반복이 여전히 존재. <br/>

### 4.3 감성 분류 실행 조건

사전학습을 완료한 기본 Light 모델 기준. 

| 항목 | 설정 |
|---|---|
| Backbone | Light (`data/light_ckpt.pth`): vocab 1,000, context 64, embedding 128, TransformerBlock 2개 |
| 데이터 | NSMC 훈련 4,000개·검증 800개, `0: 부정 / 1: 긍정` |
| 입력 | `max_length=64`, 긴 리뷰는 자르고 짧은 리뷰는 오른쪽 패딩 |
| 학습 | 3에포크, batch size 16, AdamW, learning rate `5e-4`, weight decay `0.1`, seed 42 |
| 학습 범위 | 마지막 TransformerBlock·final_norm·새 분류 헤드: 198,402개 / 전체 532,482개 |
| 손실 함수 | 마지막 non-pad 위치의 클래스 로짓과 감성 정답 사이의 교차 엔트로피 |

### 4.4 감성 분류 결과
*검증 리뷰 800개를 불러왔으며, 각 평가에서는 앞의 320개를 사용. 보고한 검증 손실과 정확도는 이 320개 기준.<br/>
<br/>
훈련 손실은 `0.797 → 0.480`, 검증 손실은 `0.848 → 0.712`로 감소.

<img alt="image" src="assets/report/section4-2-trimmed.png" /><br/>

| 리뷰 | 정답 | 예측 | 적중 |
|---|---|---|---|
| 개재미없다. 감독의 연출력의 한계 | 부정 | 긍정 | X |
| 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! | 긍정 | 긍정 | O |
| 소주미라클을 만들어라 | 부정 | 부정 | O |
| 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. | 긍정 | 긍정 | O |
| 블랙 코미디가 싫어요. | 부정 | 부정 | O |

훈련 손실은 감소했지만 검증 정확도 개선은 제한적임. 

### 4.5 Light 규모 성능 개선
- 다음 토큰 생성 : 에포크 수 5 -> 10 변경


<img width="2171" height="724" alt="image" src="https://github.com/user-attachments/assets/0a63c712-5f4a-463a-bab3-480436247e32" /><br/>


- 사전학습의 검증 손실이 에포크 수가 늘어남에 따라 유의미한 개선이 확인됨. (`5.633 → 4.993`)<br/>
<img alt="image" src="assets/report/section4-4-trimmed.png" /><br/>

- 실제 생성된 문장도 에포크 수가 늘어남에 따라 표현이 더 다양해지고 문장 형태가 일부 나타남을 확인.


<img width="2171" height="724" alt="image" src="https://github.com/user-attachments/assets/36be0127-22cd-42ce-a0ca-1e70f3ad7319" /><br/>

- 감성 분류의 손실 함수 그래프에서도 변화가 생겼지만, 큰 개선은 없었음(`0.712 → 0.681`).<br/>
  분류 학습 후반에 **검증 손실이 정체되는 모습**을 보여, 학습률을 먼저 낮춰 개선이 일어나는지 실험 진행.<br/>


<img width="2171" height="724" alt="image" src="https://github.com/user-attachments/assets/cc86714d-da82-466b-9dd8-d4e605cd7b06" /><br/>

- 큰 변화는 없었지만, 1e-4에서 **검증 손실이 계속 감소하는 경향**을 보여 분류 학습을 10에포크로 늘린 후 추가 학습의 효과와 과적합 여부를 확인.<br/>


<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/8e59b68a-0cb7-4dcb-9295-1d0e3669d6ad" /><br/>


- 학습률을 1e-4로 고정하고 학습을 3→10에포크로 늘린 결과 훈련 손실은 0.620→0.470으로 감소했지만,<br/> **검증 손실은 0.674→0.694로 증가해 과적합 경향**이 나타남.<br/>
- 이를 완화할 수 있는지 확인하기 위해, 나머지 조건을 유지하고 dropout을 0.1→0.2로 높여 비교 실험을 진행.<br/>


<img width="2098" height="750" alt="image" src="https://github.com/user-attachments/assets/1e883a3d-e6ce-4ae9-8ae9-7805c378529a" /><br/>

Dropout을 0.1→0.2로 높인 결과, 최종 훈련 손실은 0.470→0.564로 증가했지만 검증 손실은 0.694→0.676으로 감소.<br/>
훈련·검증 손실의 격차와 학습 후반의 검증 손실 상승이 줄어들어 이번 실험에서는 과적합이 일부 완화된 것으로 보임.<br/>
다만 학습 중 최저 검증 손실은 거의 같았기 때문에, 도달 가능한 최고 성능까지 개선됐다고 보기는 어려움.<br/>

---

## 5. 문제와 해결


| 증상 | 최소 입력·재현 조건 | 실제 상태·확인할 조건 | 원인·가설 | 수정 후 검증 |
|---|---|---|---|---|
| 추가 학습이 도움이 되는지, 과적합을 일으키는지 불명확 | 전체 가중치 학습, 데이터·학습률 고정, `3 → 10epoch` | 검증 손실이 0.674에서 0.694로, 에포크를 늘리기 전보다 늘어남 | 학습 부족과 과적합 가능성을 함께 확인할 필요 | dropout 0.1->0.2 로 변경하여 과적합 경향성 완화(0.694 -> 0.676) |
| 생성 중 `IndexError: index -1 is out of bounds ... size 0` | 입력 `(1, 4)`, `context_size=32`, 새 토큰 1개 생성 | `idx[:, 32:]`가 `(1, 0)`이 되어 마지막 위치를 선택할 수 없음 | 최근 토큰을 가져와야 하는데 앞의 토큰을 버리는 슬라이싱 사용 | `idx[:, -context_size:]`로 수정.<br/> 생성 결과가 `(1, 5)`이고 원래 입력을 유지하는지 확인 |

---

## 6. 참고와 AI 사용

 사용 사실과 검증 과정을 기록.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 | 밑바닥부터 만들면서 배우는 LLM (LayerNorm, FeedForward, shortcut, TransformerBlock) | 4.5까지 직접 구현 | attention·model 테스트 실행 (25개 통과) |
| AI | Day 7 개념: `GPTModel.forward`, loss 계산, 생성 | `forward`, `generate_text_simple`, `calc_loss_batch` 직접 구현 | 테스트 40개 통과, notebook에서 shape 출력 확인 |
| HINTS.md Day 8 / AI | Day 8 분류 개념: 마지막 non-pad token의 logits를 쓰는 이유, `last_token_logits` 라인별 설명, argmax로 긍정·부정을 판단하는 방식 | HINTS.md의 Day 8 단계를 보고 `last_token_logits` 구현 | 전체 테스트 84개 통과, NSMC label이 0=부정, 1=긍정임을 확인 |

---

## 7. 회고

다시 구현할 때 확인할 것:  
 - 동일 규모에서 GELU가 아닌 다른 비선형 함수를 적용하면 손실 함수 그래프가 어떻게 변하는 지 확인
 - 규모를 늘린 후 현재까지 진행한 테스트(에포크, 학습률 등의 파라미터 변경 후 비교)를 적용하면 감성 분류 성능에 어떠한 변화가 생기는지 확인
