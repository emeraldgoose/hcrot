"""Generate synthetic Korean training text from a local teacher model.

Calls an OpenAI-compatible chat endpoint on localhost (for example a
local server wrapping Apple Foundation Models) with prompts sampled
from a combinatorial matrix of topic x format x level x length, so a
small student model sees diverse but easy, clean Korean text in the
style of TinyStories.

Output is JSONL, one {"prompt", "text", "meta"} record per line.
Rerunning with the same --output resumes by counting existing lines.

Example:
    python scripts/generate_synthetic.py \
        --base-url http://localhost:8080/v1 --count 1000 \
        --output data/synthetic-ko.jsonl
"""

import argparse
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

TOPICS = [
    '학교생활', '친구와의 우정', '가족', '음식과 요리', '여행', '동물',
    '날씨와 계절', '운동', '음악', '책과 독서', '영화', '과학 실험',
    '우주', '바다', '산과 숲', '도시 생활', '시골 생활', '직장 생활',
    '돈과 저축', '건강', '감정과 마음', '꿈과 목표', '역사 이야기',
    '한국 문화', '명절', '교통수단', '컴퓨터와 기술', '환경 보호',
    '식물 키우기', '반려동물', '요리 레시피', '쇼핑', '취미 생활',
    '그림 그리기', '사진', '게임', '수학 퍼즐', '언어 공부',
    '봉사 활동', '이웃과의 관계', '어린 시절 추억', '미래 상상',
    '로봇', '발명품', '날씨 변화', '강과 호수', '별과 달',
    '시간 관리', '습관 만들기', '실패와 도전',
]

FORMATS = [
    ('짧은 이야기', '주인공이 등장하는 짧은 이야기를 써줘.'),
    ('대화', '두 사람이 나누는 자연스러운 대화를 써줘. 각 대사는 줄을 바꿔줘.'),
    ('설명문', '쉽게 풀어 설명하는 글을 써줘.'),
    ('일기', '하루를 돌아보는 일기 형식으로 써줘.'),
    ('편지', '누군가에게 보내는 편지 형식으로 써줘.'),
    ('질문과 답변', '질문 하나와 그에 대한 답변을 써줘.'),
    ('뉴스 기사', '신문 기사처럼 객관적으로 써줘.'),
    ('사용 설명서', '단계별로 따라 할 수 있게 설명해줘.'),
]

LEVELS = [
    '초등학생이 이해할 수 있는 아주 쉬운 말로',
    '중학생이 이해할 수 있는 쉬운 말로',
    '일반 성인이 읽는 자연스러운 말로',
]

LENGTHS = [150, 300, 500, 800]

NAMES = ['민준', '서연', '지우', '하은', '도윤', '시우', '예준', '수아',
         '지아', '현우', '다은', '준서', '채원', '태양', '유나', '건우']


def build_prompt(rng):
    """Sample one prompt from the combinatorial matrix."""
    topic = rng.choice(TOPICS)
    format_name, format_instruction = rng.choice(FORMATS)
    level = rng.choice(LEVELS)
    length = rng.choice(LENGTHS)
    name = rng.choice(NAMES)
    prompt = (
        f'주제는 "{topic}"이야. {level}, {length}자 정도로 써줘. '
        f'{format_instruction} '
        f'등장인물이나 예시가 필요하면 "{name}"라는 이름을 써줘. '
        f'제목이나 설명 없이 본문만 써줘.'
    )
    meta = {'topic': topic, 'format': format_name,
            'level': level, 'length': length, 'name': name}
    return prompt, meta

def stream_to_payload(raw_response: str) -> dict:
    full_content = []
    role = "assistant"
    finish_reason = None
    meta = {
        "id": "",
        "created": 0,
        "model": "system"
    }

    for line in raw_response.splitlines():
        line = line.strip()
        if not line or line == "data: [DONE]":
            continue

        if line.startswith("data: "):
            try:
                chunk = json.loads(line[6:])
                
                # 메타데이터 업데이트 (id, created, model 등)
                if chunk.get("id"):
                    meta["id"] = chunk["id"]
                if chunk.get("created"):
                    meta["created"] = chunk["created"]
                if chunk.get("model"):
                    meta["model"] = chunk["model"]

                choices = chunk.get("choices", [])
                if choices:
                    choice = choices[0]
                    delta = choice.get("delta", {})
                    
                    # role 추출
                    if "role" in delta:
                        role = delta["role"]
                    # 텍스트 청크 누적
                    if "content" in delta and delta["content"] is not None:
                        full_content.append(delta["content"])
                    # 종료 사유 추출
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                        
            except json.JSONDecodeError:
                continue

    # 일반 ChatCompletion 응답과 동일한 구조로 조립
    return {
        "id": meta["id"],
        "object": "chat.completion",
        "created": meta["created"],
        "model": meta["model"],
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": role,
                    "content": "".join(full_content)
                },
                "finish_reason": finish_reason
            }
        ]
    }

def call_teacher(base_url, model, prompt, api_key, timeout=120):
    """One chat completion against an OpenAI-compatible endpoint."""
    body = json.dumps({
        'model': model,
        'messages': [
            {'role': 'system',
             'content': '당신은 한국어로 글을 쓰는 작가입니다.'},
            {'role': 'user', 'content': prompt},
        ],
        'temperature': 0.9,
    }).encode('utf-8')
    request = urllib.request.Request(
        base_url.rstrip('/') + '/chat/completions', data=body,
        headers={'Content-Type': 'application/json',
                 'Authorization': f'Bearer {api_key}'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = stream_to_payload(response.read().decode('utf-8'))
    return payload['choices'][0]['message']['content'].strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:1976/v1',
                        help='OpenAI-compatible endpoint base URL')
    parser.add_argument('--model', default='system',
                        help='model name sent to the endpoint')
    parser.add_argument('--api-key', default='local',
                        help='bearer token, if the server checks one')
    parser.add_argument('--count', type=int, default=1000,
                        help='total records to generate')
    parser.add_argument('--output', default='data/synthetic-ko.jsonl')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1,
                        help='parallel requests to the teacher')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    done = 0
    if os.path.exists(args.output):
        with open(args.output, encoding='utf-8') as handle:
            done = sum(1 for _ in handle)
    if done >= args.count:
        print(f'already have {done} records in {args.output}')
        return

    rng = random.Random(args.seed)
    # Skip prompts already generated so a resumed run stays diverse.
    for _ in range(done):
        build_prompt(rng)

    jobs = [build_prompt(rng) for _ in range(done, args.count)]

    def generate(job):
        prompt, meta = job
        text = call_teacher(args.base_url, args.model, prompt, args.api_key)
        return prompt, meta, text

    started = time.time()
    written = 0
    with open(args.output, 'a', encoding='utf-8') as handle:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for prompt, meta, text in pool.map(generate, jobs):
                if len(text) < 30:
                    continue
                handle.write(json.dumps(
                    {'prompt': prompt, 'text': text, 'meta': meta},
                    ensure_ascii=False) + '\n')
                handle.flush()
                written += 1
                if written % 50 == 0:
                    rate = written / (time.time() - started)
                    print(f'{done + written}/{args.count} records, '
                          f'{rate:.2f} records/s')
    print(f'done: {args.output}')


if __name__ == '__main__':
    main()
