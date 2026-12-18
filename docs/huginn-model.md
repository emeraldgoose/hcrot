# Python으로 Looped Transformer 바닥부터 구현하기[3] (Prelude, Recurrent Core, Coda)

> 지난 글에서 sandwich norm 블록을 구현했습니다. 이번 글에서는 블록들을 조립해 Huginn 본체를 완성합니다. 핵심은 세 가지입니다. 입력을 매 iteration마다 재주입하는 adapter, 같은 가중치를 반복 호출할 때의 backward, 그리고 truncated backpropagation입니다.

## 전체 구조

수식으로는 네 줄이면 끝납니다.

$e = P(x)$

$s_0 \sim \mathcal{N}(0, \sigma_s^2 I)$

$s_i = R(e, s_{i-1})$ for $i = 1, \dots, r$

$\text{logits} = C(s_r) E^\top$

- **Prelude $P$**: 토큰 임베딩에 스케일 $\gamma = \sqrt{h}$를 곱한 뒤 sandwich 블록 $l_P$개를 통과시킵니다.
- **Recurrent core $R$**: adapter $A: \mathbb{R}^{2h} \to \mathbb{R}^h$가 $[s_{i-1}; e]$를 받아 $h$차원으로 투영하고, sandwich 블록 $l_R$개를 통과시킵니다. 입력 $e$를 처음 한 번이 아니라 매 iteration마다 다시 넣는 것이 반복을 안정시키는 핵심 장치입니다.
- **Coda $C$**: 최종 상태 $s_r$를 RMSNorm $n_c$로 rescale하고, sandwich 블록 $l_C$개를 통과시킨 뒤, 같은 $n_c$로 다시 정규화해 tied embedding $E^\top$로 투영합니다. 원본 구현에서 $n_c$(`ln_f`)는 core 출구와 head 앞에서 두 번 공유됩니다.

기본값은 hcrot용 축소안 $(l_P, l_R, l_C) = (1, 2, 1)$, $h = 512$입니다. 어휘 16,384개 기준으로 파라미터는 약 21.8M개(임베딩 8.4M 포함)입니다.

### Forward

```python
    def _core_step(self, state: NDArray, e: NDArray, start_pos: int) -> NDArray:
        x = self.adapter(np.concatenate([state, e], axis=-1))
        for block in self.core:
            x = block(x, start_pos=start_pos)
        return x

    def forward(self,
                tokens: NDArray,
                num_iterations: Optional[int] = None,
                initial_state: Optional[NDArray] = None,
                start_pos: int = 0,
                rng: Optional[_host_np.random.Generator] = None
        ) -> NDArray:
        # tokens: (bsz, seq) of token ids. Returns logits (bsz, seq, vocab).
        if num_iterations is None:
            if self.training:
                num_iterations = self.sample_iterations(rng)
            else:
                num_iterations = self.mean_iterations
        if num_iterations < 1:
            raise ValueError('num_iterations must be at least 1')
        self._num_iterations = num_iterations
        self._start_pos = start_pos

        e = self.token_embedding(tokens) * self.embedding_scale
        for block in self.prelude:
            e = block(e, start_pos=start_pos)
        self._e = e

        if initial_state is not None:
            state = initial_state
        else:
            state = self._initial_state(tuple(e.shape))

        # Keep only the states the truncated backward needs: the input
        # of each of the last backprop_iterations steps, plus s_r.
        keep = min(num_iterations, self.backprop_iterations) + 1
        states = [state]
        for _ in range(num_iterations):
            state = self._core_step(state, e, start_pos)
            states.append(state)
            if len(states) > keep:
                states.pop(0)
        self._states = states

        x = self.ln_f(state)
        for block in self.coda:
            x = block(x, start_pos=start_pos)
        self._final_hidden = self.ln_f(x)
        return self._final_hidden @ self.token_embedding.weight.swapaxes(-1, -2)
```

forward에서 상태 $s_i$를 전부 저장하지 않고 마지막 $k+1$개만 유지합니다. $r$이 아무리 커도 저장 메모리가 $k$에만 의존하게 하기 위해서입니다.

## 반복 횟수 샘플링과 초기 상태

학습 시 $r$은 고정하지 않고 log-normal Poisson 분포에서 샘플링합니다.

$\tau \sim \mathcal{N}(\log \bar{r} - \frac{1}{2}\sigma^2, \sigma)$, $\sigma = \frac{1}{2}$

$r \sim \mathcal{P}(e^\tau) + 1$

대부분 $\bar{r}$보다 작은 값이 나오지만 가끔 큰 값이 나오는 heavy tail 분포라, 추론 시 $r$을 키워도 모델이 동작합니다. 평균은 대략 $\bar{r} + 1$입니다. 평가 모드에서는 $\bar{r}$로 고정합니다.

초기 상태 $s_0$는 분산 $\sigma_s^2 = 2/5$인 truncated normal($3\sigma$에서 절단)에서 샘플링합니다. 무작위 상태에서 시작해야 반복이 초기값에 무관한 고정점으로 수렴하는 path independence를 학습합니다.

## 초기화

Huginn은 Takase et al.의 초기화를 사용합니다.

- 일반 파라미터: 분산 $\sigma_h^2 = \frac{2}{5h}$인 truncated normal
- out-projection(attention의 out, MLP의 down): 분산 $\frac{1}{5hl}$, 여기서 $l = l_P + \bar{r} l_R + l_C$는 유효 깊이
- 임베딩 출력 스케일 $\gamma = \sqrt{h}$
- RMSNorm weight는 1, Query/Key bias는 0

유효 깊이로 out-projection을 줄이는 이유는, 잔차 스트림에 더해지는 횟수가 저장된 층 수가 아니라 펼쳐진 깊이에 비례하기 때문입니다.

## Backward: recompute와 truncated backpropagation

hcrot의 수동 backward에는 반복 구조 특유의 문제가 있습니다. 각 층이 forward 입력과 중간값을 자기 자신에 캐시하는데, 같은 core 블록을 $r$번 호출하면 캐시가 매번 덮어써져 마지막 iteration의 것만 남습니다. 그대로 backward를 $r$번 호출하면 틀린 기울기가 나옵니다.

해법은 recompute(checkpointing)입니다. forward에서는 상태 $s_i$만 저장하고, backward에서는 역순으로 각 $s_{i-1}$에서 core step을 다시 실행해 캐시를 복원한 뒤 backward를 호출합니다. 파라미터 기울기는 iteration마다 합산하고, 업데이트는 옵티마이저가 한 번만 수행합니다. 활성화 메모리를 아끼는 대신 backward에서 core forward를 한 번 더 계산합니다.

여기에 truncated backpropagation을 겹칩니다. 기울기는 마지막 $k$번 iteration까지만 전파하고, 그 경계의 상태는 상수로 취급합니다. 그래도 prelude는 기울기를 받습니다. $e$가 마지막 $k$번 iteration에도 재주입되기 때문입니다.

$\frac{\partial L}{\partial e} = \sum_{i=r-k+1}^{r} \frac{\partial L}{\partial [s_{i-1}; e]} \Big|_{e \text{ 부분}}$

공유되는 모듈이 두 곳 더 있습니다.

- **tied embedding**: 입력 임베딩과 출력 head가 같은 행렬 $E$를 쓰므로, 기울기는 두 경로의 합입니다. $\frac{\partial L}{\partial E} = \text{EmbeddingBackward}(\gamma \frac{\partial L}{\partial (\gamma E(x))}) + (d\text{logits})^\top h$
- **공유 $n_c$**: core 출구와 head 앞에서 두 번 쓰이므로 캐시가 덮어써집니다. 두 번째 사용의 backward를 먼저 수행하고, $s_r$에서 forward를 다시 실행해 첫 번째 사용의 캐시를 복원한 뒤 backward합니다. 기울기는 합산합니다.

```python
    def backward(self, dz: NDArray) -> Tuple[Dict[str, NDArray], Dict[str, NDArray]]:
        """Gradients w.r.t. all parameters, given d loss / d logits."""
        dw: Dict[str, NDArray] = {}
        db: Dict[str, NDArray] = {}

        # Tied head: logits = final_hidden @ E^T.
        weight = self.token_embedding.weight
        d_final = dz @ weight
        d_embedding_head = (
            dz.reshape(-1, self.vocab_size).swapaxes(-1, -2)
            @ self._final_hidden.reshape(-1, self.embed_dim)
        )

        # ln_f, second use (before the head). Its cache still holds the
        # coda output from forward.
        d_x, ln_f_dw, _ = self.ln_f.backward(d_final)
        _add_grads(dw, 'ln_f', {'weight': ln_f_dw})

        for i in reversed(range(self.coda_layers)):
            d_x, block_dw, block_db = self.coda[i].backward(d_x)
            _add_grads(dw, f'coda.{i}', block_dw)
            _add_grads(db, f'coda.{i}', block_db)

        # ln_f, first use (rescaling s_r). The second use overwrote its
        # cache, so recompute the forward on s_r to restore it.
        self._recompute(lambda: self.ln_f(self._states[-1]))
        d_state, ln_f_dw, _ = self.ln_f.backward(d_x)
        _add_grads(dw, 'ln_f', {'weight': ln_f_dw})

        # Core iterations, last backprop_iterations only. Each step is
        # recomputed from its stored input state to restore the caches
        # of the shared adapter/blocks before calling backward.
        d_e = np.zeros(tuple(self._e.shape))
        for state_in in reversed(self._states[:-1]):
            self._recompute(lambda s=state_in: self._core_step(s, self._e, self._start_pos))
            for i in reversed(range(self.core_layers)):
                d_state, block_dw, block_db = self.core[i].backward(d_state)
                _add_grads(dw, f'core.{i}', block_dw)
                _add_grads(db, f'core.{i}', block_db)
            d_concat, adapter_dw, _ = self.adapter.backward(d_state)
            _add_grads(dw, 'adapter', {'weight': adapter_dw})
            d_state = d_concat[..., :self.embed_dim]
            d_e = d_e + d_concat[..., self.embed_dim:]
        # If truncated, d_state now points into the detached state and
        # is discarded; d_e only collected the last iterations' injections.

        for i in reversed(range(self.prelude_layers)):
            d_e, block_dw, block_db = self.prelude[i].backward(d_e)
            _add_grads(dw, f'prelude.{i}', block_dw)
            _add_grads(db, f'prelude.{i}', block_db)

        _, d_embedding_input = self.token_embedding.backward(d_e * self.embedding_scale)
        _add_grads(dw, 'token_embedding',
                   {'weight': d_embedding_input + d_embedding_head})

        return dw, db
```

dropout이 core에 없으므로 recompute한 forward는 원래 forward와 정확히 같습니다. 이것이 지난 글에서 attention에 dropout을 넣지 않은 이유입니다.

옵티마이저에는 `Huginn` 분기를 추가했습니다. `Sequential`로 감싼 경우와 `Huginn` 자체가 모델인 경우 모두 동작합니다.

생성도 최소 형태로 넣었습니다. KV 캐시 없이 매 토큰 전체를 다시 계산하는 greedy 생성입니다.

## 검증

**수치 기울기 검사.** $r = 3$, $k \geq r$인 전체 역전파에서 대표 파라미터(임베딩, adapter, $n_c$, core MLP down 등)의 기울기를 중심 차분과 비교했습니다. 최대 절대 오차는 $5.8 \times 10^{-9}$ 수준입니다.

**PyTorch 오라클 대조.** 모델 전체를 PyTorch로 재조립해(prelude, 입력 재주입 core 3회 반복, 공유 $n_c$, coda, tied head) forward logits와 **모든 파라미터**의 기울기를 비교했습니다. 허용 오차 $10^{-6}$ 안에서 일치합니다.

**Truncated backward 동등성.** $r = 4, k = 2$로 자른 기울기가, 경계 상태 $s_2$를 분리(detach)한 채 마지막 2회만 실행한 기울기와 정확히 같은지 확인했습니다. truncated 기울기는 수치 기울기와는 당연히 다르므로, 이 동등성이 올바른 검증 방법입니다.

**MLX 대조.** 동일 가중치(state_dict)로 NumPy와 MLX 양쪽에서 $r = 3, k = 2$ forward/backward를 비교했습니다. logits와 기울기 56개 텐서 전체에서 최대 오차 $4.5 \times 10^{-6}$입니다. 단, Linux CPU MLX 기준이며 Apple Silicon GPU 확인은 아직 남아 있습니다.

**학습 동작.** 작은 배치(어휘 32, $h = 16$)를 $r = 4, k = 2$ truncated 설정으로 30 스텝 학습시키면 cross-entropy가 3.64에서 0.89로 떨어집니다.

그 외 성질 테스트: causal성(마지막 토큰 변경이 이전 logits에 무영향), 초기화 스케일, $r$ 샘플링 평균 $\approx \bar{r} + 1$, 평가 모드에서 $r = \bar{r}$ 고정, state_dict 왕복, greedy 생성 형태.

```
$ python -m unittest tests.test_huginn_model -v
Ran 8 tests in 10.727s
OK
```

기초 모듈, 블록, PyTorch 오라클 테스트까지 합치면 총 39개 테스트가 통과합니다.

## 다음 단계

모델이 완성됐으니 다음은 학습 파이프라인입니다.

- 한국어 BPE 토크나이저 학습 (SFT 특수 토큰 예약)
- FineWeb-2 한국어 스트리밍, 필터링, memmap 샤드 저장
- 학습 루프: $r$ 샘플링, truncated backward, 체크포인트
- 맥 GPU에서 MLX 처리량 측정 후 토큰 예산 결정

## 코드

- https://github.com/emeraldgoose/hcrot (`feat/huginn-foundation` 브랜치)
- `hcrot/layers/huginn.py`
- `tests/test_huginn_model.py`, `tests/test_huginn_torch_oracle.py`

## Reference

- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)
- [recurrent-pretraining (공식 구현)](https://github.com/seal-rg/recurrent-pretraining)

---

*이 문서는 Meta의 Muse Spark가 작성했습니다.*
