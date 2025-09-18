# 프롬프트 관리 시스템

## 개요
버전 관리와 역할 기반 구조를 지원하는 고급 프롬프트 관리 시스템입니다.

## 디렉토리 구조

```
prompts/
├── templates/
│   ├── versions.yaml          # 버전 관리 설정
│   ├── v1/                    # 버전 1
│   │   ├── system/           # 시스템 프롬프트
│   │   │   ├── intent_classification.yaml
│   │   │   ├── context_resolution.yaml
│   │   │   └── general_assistant.yaml
│   │   ├── user/             # 사용자 프롬프트
│   │   │   ├── context_resolution.yaml
│   │   │   └── question_template.yaml
│   │   └── assistant/        # 어시스턴트 프롬프트
│   │       └── error_response.yaml
│   └── v2/                    # 버전 2 (향후)
├── models.py                  # 데이터 모델
├── loader.py                  # 파일 로더
├── cache.py                   # 캐싱 관리
├── base_manager.py            # 기본 매니저
├── version_manager.py         # 버전 관리
├── enhanced_manager.py        # 향상된 매니저
└── manager.py                 # 메인 인터페이스
```

## 사용법

### 기본 사용

```python
from app.workflows.prompts import get_prompt_manager

# 매니저 인스턴스 가져오기
manager = get_prompt_manager()

# 프롬프트 조회
prompt = manager.get("intent_classification")

# 변수가 있는 프롬프트
prompt = manager.get("question_template",
                    topic="AI",
                    context="Machine learning basics")
```

### 역할별 프롬프트 사용

```python
from app.workflows.prompts import (
    get_system_prompt,
    get_user_prompt,
    get_assistant_prompt
)

# 시스템 프롬프트
system = get_system_prompt("general_assistant")

# 사용자 프롬프트
user = get_user_prompt("question_template",
                       topic="Python",
                       context="Programming")

# 어시스턴트 프롬프트
assistant = get_assistant_prompt("error_response",
                                error_type="API Error",
                                error_message="Connection timeout")
```

### 버전 관리

```python
# 특정 버전 사용
manager = get_prompt_manager(version="v1")

# 버전 목록 조회
versions = manager.list_versions()

# 버전 비교
comparison = manager.compare_versions(
    "intent_classification",
    "v1",
    "v2"
)
```

### 고급 기능

```python
# 폴백 프롬프트
prompt = manager.get_with_fallback(
    ["custom_prompt", "default_prompt"]
)

# 사용 통계
stats = manager.get_usage_stats()
most_used = manager.get_most_used_prompts(top_n=5)

# 프롬프트 내보내기
manager.export_prompts(
    output_dir=Path("exports"),
    version="v1",
    format="yaml"
)
```

## 프롬프트 작성 가이드

### YAML 구조

```yaml
metadata:
  name: prompt_name           # 고유 이름 (필수)
  version: "1.0"              # 버전
  type: system               # system/user/assistant
  description: "프롬프트 설명"
  variables:                 # 템플릿 변수
    - var1
    - var2
  tags:                      # 태그
    - tag1
    - tag2

template: |
  프롬프트 템플릿 내용
  변수 사용: {var1}
  다른 변수: {var2}
```

### 역할별 가이드라인

#### System 프롬프트
- AI의 역할과 행동 지침 정의
- 일관된 응답 스타일 설정
- 제약사항과 규칙 명시

#### User 프롬프트
- 사용자 입력 템플릿
- 질문 형식 정의
- 컨텍스트 포함

#### Assistant 프롬프트
- 응답 템플릿
- 에러 메시지
- 확인 메시지

## 버전 관리 정책

### 버전 네이밍
- `v1`, `v2`, `v3` 형식 사용
- 메이저 변경사항만 새 버전으로

### 버전 상태
- `active`: 프로덕션 사용
- `testing`: 테스트 중
- `deprecated`: 사용 중단 예정
- `inactive`: 비활성

### 마이그레이션
- 버전 간 프롬프트 이름 변경 지원
- deprecated 프롬프트 경고
- 자동 폴백 메커니즘

## 모범 사례

1. **명확한 이름 사용**: 프롬프트 용도를 명확히 나타내는 이름
2. **버전 문서화**: 각 버전의 변경사항 기록
3. **변수 검증**: 템플릿 변수 선언 및 검증
4. **태그 활용**: 프롬프트 분류 및 검색
5. **테스트 우선**: 새 버전은 testing 상태로 시작

## 문제 해결

### 프롬프트를 찾을 수 없는 경우
- 파일 경로 확인
- 버전 디렉토리 확인
- 캐시 초기화: `manager.reload()`

### 변수 에러
- metadata.variables에 변수 선언
- 템플릿의 {변수명} 형식 확인
- 호출 시 모든 필수 변수 제공

### 버전 충돌
- versions.yaml 파일 확인
- 현재 버전 상태 확인
- 마이그레이션 규칙 검토