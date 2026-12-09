# REPORT — mini GPT LLM 구현



## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302| 3| 이민호, 이정욱, 유재성| 각자 구현 후 코어 타임에 리뷰|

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
<img width="1630" height="965" alt="image" src="https://github.com/user-attachments/assets/8e01fc2d-beff-44e1-8c28-30743b5b486a" />








---

## 2. 핵심 구현


### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

텍스트를 UTF-8 바이트로 변환한 뒤, 인접 토큰 쌍의 빈도를 세어 가장 자주 등장하는 쌍을 새 토큰으로 병합했다. 새 토큰의 바이트는 두 토큰의 바이트를 이어 붙여 구성하고, 학습한 병합 순서를 인코딩에서도 유지했다.

쌍이 겹치는 경우 같은 위치를 중복 병합하지 않도록, 왼쪽부터 확인해 병합 시 두 칸을 이동했다. 손으로 계산한 병합 결과와 비교하고, 한글·영문이 섞인 텍스트의 encode → decode 결과가 원문과 같은지 확인했다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

토큰 시퀀스를 슬라이딩 윈도로 잘라 입력과 정답을 구성했다. 각 위치에서 다음 토큰을 예측하도록 정답은 입력보다 한 위치 뒤에서 시작하며, 두 텐서는 모두 (B, T) 형태를 갖는다. 마지막 샘플에서도 정답 토큰이 존재하도록 시작 위치의 범위를 제한했다.

토큰 임베딩에 위치 임베딩을 더해 토큰의 종류와 순서를 함께 표현했다. 입력·정답이 한 칸 차이인지 확인하고, 같은 토큰도 위치가 다르면 임베딩을 더한 결과가 달라지는지 확인했다.

### 2.3 Attention (single-head, causal multi-head)

Q와 K의 내적으로 토큰 간 참고 점수를 계산하고, head 차원의 제곱근으로 나누어 점수의 규모를 조절했다. 참고할 토큰 방향인 마지막 축에 softmax를 적용한 뒤 V의 가중합을 구해 문맥 정보를 모았다.

미래 위치의 점수는 softmax 전에 −∞로 바꾸어 해당 가중치가 0이 되게 했으며, 현재 토큰도 참고할 수 있도록 대각선은 가리지 않았다. Multi-head에서는 Q·K·V를 (B, H, T, D)로 나누어 같은 attention 함수를 호출하고, 계산 결과를 다시 결합해 출력 projection을 적용했다. 마스크 적용 전·후 가중치를 비교하고, 미래 토큰을 변경해도 과거 출력이 유지되는지 확인했다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

LayerNorm은 각 토큰의 마지막 feature 축을 기준으로 정규화하고, FFN은 차원을 4배로 확장한 뒤 GELU와 선형 변환을 거쳐 원래 크기로 되돌리도록 구성했다. TransformerBlock은 정규화 후 attention과 FFN을 적용하는 pre-LN 구조로 만들고, 각 경로에 입력을 더하는 residual 연결을 두어 표현 크기를 유지했다.

GPT는 토큰·위치 임베딩을 블록들과 최종 정규화에 통과시킨 뒤, out_head로 어휘별 로짓 (B, T, V)을 출력한다. 손실 계산에서는 로짓과 정답을 각각 (B×T, V), (B×T,)로 펼쳐 위치별 대응을 유지하고, softmax 전 로짓으로 교차 엔트로피를 계산했다.

생성 시에는 최근 context_size개 토큰만 모델에 넣고, 마지막 위치에서 점수가 가장 큰 토큰을 선택해 입력 뒤에 붙이는 과정을 반복했다. Shape trace로 텐서 흐름을 확인하고, 초기 손실과 tiny-batch overfit으로 손실 계산과 가중치 갱신이 동작하는지 확인했다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

사전 학습 모델을 동결한 뒤 어휘 예측 헤드를 클래스 수에 맞는 Linear로 교체하고, 마지막 TransformerBlock·final_norm·새 분류 헤드만 학습하도록 설정했다. 기존 언어 표현을 재사용하면서 분류에 필요한 부분을 조정하도록 한 것이다.

문장 분류에는 실제 토큰 중 앞선 문장 전체를 참고할 수 있는 마지막 유효 위치를 사용했다. 오른쪽 패딩 조건을 이용해 non-pad 토큰 수에서 1을 빼 인덱스를 구하고, 전부 패딩인 샘플은 실습 조건에 따라 위치 0을 선택했다. 샘플 번호와 해당 위치를 짝지어 (B, T, num_classes) 출력에서 (B, num_classes) 점수를 가져왔으며, 평가 모드에서 패딩 길이만 바꿔도 선택한 출력이 유지되는지 확인했다.


---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): 84 passed
- 초기 loss와 `ln(vocab_size)` 비교: 5.861 vs 5.704
- tiny-batch overfit: 초기 loss 5.718 -> 최종 loss 0.0030 (200 step)
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
<img width="1700" height="925" alt="image" src="https://github.com/user-attachments/assets/6d6c3363-5990-4b9e-814b-1a009db09a6f" />

미래 token 변경 해도 과거 출력 동일함 확인

---

## 4. 규모별 실행

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160| 67| 1/1| 5.750->4.556| 5.802->4.434|
| Light | 1000 | 64 | 660,224| 800| 5/5| 7.058->5.440| 7.064->5.633|
| Basic | 3000 | 128 | 2,954,112| 784| 2/2| 8.156->6.759| 8.162->6.805|

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: 

[Smoke]
<br/>
<img width="700" height="400" alt="image" src="https://github.com/user-attachments/assets/81c5b023-dced-4d60-8583-6493894d6866" />
<br/>
  - 초반에 훈련·검증 손실이 빠르게 감소. <br/>
  - 마지막 구간에서 훈련 손실은 조금 상승했지만, 검증 손실은 계속 감소.<br/>
  - 작은 데이터와 짧은 학습으로 전체 학습 과정이 동작하는 것을 확인한 결과.
<br/>
[Light]
<br/>
<img width="700" height="400" alt="image" src="https://github.com/user-attachments/assets/01ac6835-d4a3-40ea-80b3-58d3e76f1ce2" />
<br/>
  - 초반 손실 감소 이후 완만한 구간을 거쳐 다시 감소.<br/>
  - 마지막에는 훈련 손실이 검증 손실보다 낮고, 두 값의 차이는 0.193.<br/>
  - 검증 손실도 감소하고 있어, 기록된 구간에서는 학습이 검증 데이터의 예측에도 도움이 됨.
<br/>
[Basic]
<br/>
<img width="700" height="400" alt="image" src="https://github.com/user-attachments/assets/9e85b513-7e3c-4d65-8c6f-2cf9375ef714" />
<br/>

    
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:
<br/>
<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/ef753e91-30cf-4b7c-bd6f-8ea89e8e59f4" />
<br/>

---

## 5. 오류와 해결


| 증상 | 최소 입력·재현 조건 | 실제 상태·확인할 조건 | 원인·가설 | 수정 후 검증 |
|---|---|---|---|---|
| 학습 loss는 감소하지만 검증 정확도가 약 56%에서 정체 | Light 모델, 분류 학습 4천 개, 3epoch, 일부 가중치만 학습 | 학습 성능의 개선이 검증 성능으로 충분히 이어지지 않음 | 학습률이 커서 사전 학습 표현을 지나치게 수정할 가능성 | 학습률을 `5e-4 → 1e-4`로 낮춤. 부분 검증 정확도는 **56.25% → 56.88%**로, 뚜렷한 개선은 없었음 |
| 학습률을 낮춰도 분류 성능 개선이 작음 | 같은 사전 학습 checkpoint·데이터·seed·3epoch·학습률 `1e-4` | 기존 방식은 **198,402개** 파라미터만 학습 | 작은 규모로 사전 학습한 모델에서는 동결된 앞부분도 분류에 맞게 조정할 필요가 있다는 가설 | 전체 **532,482개** 파라미터를 학습. 검증 800개 전체 정확도 **58.75% → 59.63%**, loss **0.6759 → 0.6738**로 소폭 개선 |
| 추가 학습이 도움이 되는지, 과적합을 일으키는지 불명확 | 전체 가중치 학습, 데이터·학습률 고정, `3 → 10epoch` | 정확도와 검증 loss가 서로 다른 추세를 보임 | 학습 부족과 과적합 가능성을 함께 확인할 필요 | 매 epoch 전체 검증 수행. 정확도는 **59.63% → 64.13%**로 개선됐지만 loss는 **0.6738 → 0.7491**로 악화 |
| 생성 중 `IndexError: index -1 is out of bounds ... size 0` | 입력 `(1, 4)`, `context_size=32`, 새 토큰 1개 생성 | `idx[:, 32:]`가 `(1, 0)`이 되어 마지막 위치를 선택할 수 없음 | 최근 토큰을 가져와야 하는데 앞의 토큰을 버리는 슬라이싱 사용 | `idx[:, -context_size:]`로 수정. 생성 결과가 `(1, 5)`이고 원래 입력을 유지하는지 확인 |

---

## 6. 참고와 AI 사용

 사용 사실과 검증 과정을 기록.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| | | | |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
