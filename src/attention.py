"""
Causal Multi-Head Self-Attention.  (교재 3.6.2)  ★ 이 과정의 핵심입니다.

[학생 구현] forward  (약 8줄)
[제공]     __init__ (W_query, W_key, W_value, out_proj, dropout, causal mask buffer)

score, mask, softmax 계산은 Day 4에 만든 scaled_dot_product_attention을 그대로 사용합니다.
여기서 새로 익힐 개념은 "d_out개의 feature를 num_heads개 head로 나누어 동시에 계산하고 다시 합치는 것"입니다.
"""
import torch
import torch.nn as nn

try:
    from .attention_practice import scaled_dot_product_attention
except ImportError:
    from attention_practice import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out은 num_heads로 나누어떨어져야 합니다"
        # ---------------- 아래는 전부 제공됩니다 ----------------
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        # 미래 위치(대각선 위쪽)가 1인 상삼각 행렬. 대각선(자기 자신)은 가리지 않습니다.
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x, causal_mask=True, return_attention_weights=False):
        """
        TODO (약 8줄): head를 나누고, Day 4 함수로 attention을 계산한 뒤, head를 다시 합칩니다.

            B, T, d_in = x.shape
            H, D = self.num_heads, self.head_dim          # self.d_out == H * D

            단계                                            기대 shape
            1) W_query, W_key, W_value                     queries, keys, values 각각 (B, T, d_out)
            2) head 분리: 각 token의 d_out개 feature를        (B, H, T, D)
               H개 구간(각 D개)으로 나누고 head 축을 앞으로
            3) causal_mask가 True이면 self.mask를 bool로 바꿔 [:T, :T]만 사용
            4) scaled_dot_product_attention 호출            context_vec (B, H, T, D), attn_weights (B, H, T, T)
               self.dropout을 함께 넘깁니다
            5) head 결합: 2)의 역순                          (B, T, d_out)
            6) out_proj                                     (B, T, d_out)

        반환:
            return_attention_weights=False -> context_vec
            return_attention_weights=True  -> (context_vec, attn_weights)

        막히면 각 단계 뒤에서 print(t.shape)로 위 표와 대조하세요.

        자주 하는 실수:
        - (B, T, d_out)을 곧바로 (B, H, T, D)로 view  -> shape는 맞지만 token과 head가 섞임
                                                        (head 분리 테스트 실패)
        - mask를 [:T, :T]로 자르지 않음               -> shape 불일치
        - 결합할 때 축을 바꾼 뒤 바로 view              -> RuntimeError (memory layout 문제)
        - self.dropout을 넘기지 않음                   -> attention dropout 테스트 실패
        """
        #각 batch, Token, 벡터 길이.
        B, T, d_in = x.shape
        #각 어텐션 헤드 수, 헤드 하나가 사용하는 벡터 길이.
        H, D = self.num_heads, self.head_dim   

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # H X D개로 묶는다.
        queries = queries.reshape(B,T,H,D)
        keys = keys.reshape(B,T,H,D)
        values = values.reshape(B,T,H,D)
    
        # (B,H,T,D)로 맞춘다.
        queries = queries.transpose(1,2)
        keys = keys.transpose(1,2)
        values = values.transpose(1,2)

        mask = None
        if causal_mask == True : 
            mask = self.mask[:T,:T].bool()

        context_vec, attn_weights = scaled_dot_product_attention(queries,keys,values,mask,self.dropout)

        context_vec = context_vec.transpose(1,2)
        context_vec = context_vec.contiguous().view(B,T,H*D)
        
        context_vec = self.out_proj(context_vec)

        if return_attention_weights == False :
            return context_vec
        else :
            return context_vec, attn_weights


# x는 (B, T, d_in) 모양의 입력 텐서다.
# B는 한 번에 처리할 샘플 수, T는 샘플 하나의 토큰 수, d_in은 토큰 하나의 입력 벡터 길이다.
# 예를 들어 x.shape가 (8, 3, 256)이면 샘플 8개에 각각 토큰 3개가 있고,
# x[0, 2]는 첫 번째 샘플의 세 번째 토큰을 표현하는 숫자 256개다.
# H는 어텐션 헤드 수, D는 헤드 하나가 사용하는 벡터 길이다.
# 예를 들어 H=4, D=64이면 각 토큰에서 헤드 4개가 각각 숫자 64개를 사용한다.
# 아래에서 선형층이 만드는 전체 출력 폭은 H*D다. 이 예시에서는 256이다.
# 각 토큰의 입력 벡터 전체에 학습된 Query 선형층을 적용한다. (B, T, d_in) → (B, T, H*D)
# Query는 현재 토큰이 각 토큰의 Key와 비교할 때 쓰는 벡터다.
# 이 한 줄에서 모든 헤드의 Query 성분을 계산한다. 헤드별로 구분하는 작업은 아래 reshape에서 한다.
# 같은 입력에 별도로 학습되는 Key 선형층을 적용한다. (B, T, d_in) → (B, T, H*D)
# i번째 토큰의 Query와 j번째 토큰의 Key를 내적하면, i가 j를 얼마나 참고할지 정하는 점수 하나가 나온다.
# 같은 입력에 Value 선형층을 적용한다. (B, T, d_in) → (B, T, H*D)
# Query와 Key로 참고 비율을 정하고 나면, 그 비율을 곱해서 실제로 더할 정보가 Value다.
# 각 토큰의 Query에 나란히 들어 있는 H*D개 성분을 '헤드 H개 × 헤드당 D개'로 묶는다.
# (B, T, H*D) → (B, T, H, D). 여기서는 값이나 순서를 바꾸지 않고 축을 하나 구분한다.
# 예를 들어 H=4, D=64이면 앞의 64개가 0번 헤드, 다음 64개가 1번 헤드의 Query다.
# Key도 같은 기준으로 묶는다. keys[b, t, h]는 샘플 b의 토큰 t에서 헤드 h가 사용할 길이 D의 Key다.
# Value도 같은 기준으로 묶는다. values[b, t, h]는 해당 토큰이 헤드 h를 통해 전달할 길이 D의 정보다.
# 1번 축인 토큰(T)과 2번 축인 헤드(H)의 자리를 바꾼다. (B, T, H, D) → (B, H, T, D)
# 이제 queries[b, h]를 꺼내면 한 샘플의 한 헤드가 가진 모든 토큰의 Query가 (T, D) 표로 나온다.
# 이렇게 놓으면 마지막 두 축에서 행렬곱을 할 때 샘플별·헤드별로 독립적인 어텐션을 계산할 수 있다.
# Key도 (B, H, T, D)로 맞춘다. 같은 샘플, 같은 헤드의 Query와 Key끼리 비교하기 위해서다.
# 여기서 바꾸는 축은 T와 H다. 내적을 위해 Key의 마지막 두 축(T, D)을 바꾸는 작업은 아래 함수 안에서 한다.
# Value도 (B, H, T, D)로 맞춘다. 각 헤드는 자신이 계산한 참고 비율로 같은 헤드의 Value들을 섞는다.
# 기본값 None은 위치를 가리지 않는다는 뜻이다. 이 경우 각 토큰은 뒤쪽 토큰까지 포함해 모든 위치를 볼 수 있다.
# 인과적 어텐션을 요청한 경우에는 각 토큰이 자기 자신과 앞쪽 토큰만 볼 수 있게 한다.
    # 미리 만들어 둔 마스크에서 현재 입력 길이 T에 해당하는 왼쪽 위 (T, T) 영역을 꺼낸다.
    # 행 i는 정보를 가져오는 위치, 열 j는 정보를 주는 위치다. .bool()은 각 칸을 True/False로 표현한다.
    # 이 과제의 함수에서는 True가 '가릴 칸'이다. 미래 위치(j > i)가 True이고 대각선(자기 자신)은 False다.
    # 모든 샘플과 헤드에 같은 위치 규칙을 쓰므로 마스크는 (T, T) 한 장이면 된다.

# 각 샘플의 각 헤드에서 Q @ Kᵀ로 (T, T) 점수표를 만들고, 점수를 √D로 나눈다.
# mask가 있으면 가릴 점수를 -∞로 바꾼 뒤, 행마다 softmax를 적용해 참고 비율을 구한다.
# attn_weights의 shape는 (B, H, T, T)다. attn_weights[b, h, i, j]는 샘플 b의 헤드 h에서
# i번째 토큰이 j번째 토큰에 부여한 비율이다. 과제 명세에 따라 softmax 직후 값을 반환하므로 각 행의 합은 1이다.
# context_vec 계산에는 이 비율에 self.dropout을 통과시킨 값을 쓴다. 학습 모드에서는 일부 연결이 무작위로 꺼진다.
# 이 가중치로 Value들을 가중합하면 각 토큰에 길이 D의 문맥 벡터가 생긴다. context_vec은 (B, H, T, D)다.
# 같은 토큰에서 나온 여러 헤드의 결과를 붙일 수 있게 축 순서를 되돌린다. (B, H, T, D) → (B, T, H, D)
# 이제 context_vec[b, t]에는 토큰 t를 위해 각 헤드가 만든 벡터 H개가 모여 있다.
# transpose 후에는 논리적인 축 순서와 실제 메모리에 값이 놓인 순서가 다를 수 있다.
# contiguous()로 현재 축 순서에 맞는 연속적인 메모리 배치를 확보한 뒤, view로 마지막 두 축을 합친다.
# (B, T, H, D) → (B, T, H*D). 예를 들어 같은 토큰의 64차원 벡터 4개를 옆으로 붙여 256차원 벡터 하나를 만든다.
# 각 토큰에서 나란히 붙인 헤드 결과에 학습된 출력 선형층을 적용한다.
# 이 층은 여러 헤드의 성분을 조합해 해당 토큰의 최종 출력을 만든다. 교재 설정에서는 (B, T, H*D)가 유지된다.
# 호출한 쪽에서 어텐션 가중치를 요청했는지에 따라 반환 형식을 결정한다.
# 이 옵션은 반환할 값만 바꾼다. 문맥 벡터를 만드는 데 필요한 어텐션 가중치는 위에서 이미 계산했다.
    # 기본 사용 시에는 다음 층에 전달할 토큰별 출력만 반환한다. (B, T, H*D)
    # 헤드별로 어떤 토큰을 얼마나 참고했는지 확인할 때는 출력과 참고 비율을 함께 반환한다.
    # 예를 들어 attn_weights[0, 1, 2]는 첫 샘플의 두 번째 헤드에서 세 번째 토큰이 각 위치에 준 비율 T개다.
