# 해커톤 프로젝트

> 프로젝트 한 줄 소개를 여기에 작성하세요.

## 👥 팀원
| 이름 | GitHub | 역할 |
|------|--------|------|
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |

## 🚀 시작하기
**준비물**: Git, Python 3.12 이상, [uv](https://docs.astral.sh/uv/) (`pip install uv`)

```bash
git clone https://github.com/Strawbally/hackathon.git
cd hackathon
uv sync                         # .venv 생성 + 패키지 설치 (한 번에)
uv run pre-commit install       # 커밋 전 자동 검사 켜기
cp .env.example .env            # 필요한 값 채우기 (Windows: copy)
```
VS Code로 폴더를 열면 **추천 확장 설치** 알림이 뜹니다 → 설치하세요.

> `uv` 명령을 못 찾으면 `python -m uv sync`처럼 앞에 `python -m`을 붙이세요.
> uv가 Python 다운로드 중 오류가 나면 `UV_PYTHON_DOWNLOADS=never`로 설치된 Python을 쓰게 하세요.

### 자주 쓰는 명령
| 하고 싶은 것 | 명령 |
|------|------|
| 패키지 추가 | `uv add 패키지명` |
| 실행 | `uv run python 파일.py` |
| 코드 검사·정리 | `uv run ruff check --fix .` / `uv run ruff format .` |
| 테스트 | `uv run pytest` |

### 🤖 AI 도구 사용
- 프로젝트 규칙은 [`AGENTS.md`](AGENTS.md)에 있고, Claude Code(`CLAUDE.md`)와 Copilot(`.github/copilot-instructions.md`)이 같은 규칙을 읽습니다.
- 규칙이 바뀌면 `AGENTS.md`를 고치고 `.github/copilot-instructions.md`에도 복사하세요.

## 📋 할 일 관리
- 칸반 보드: https://github.com/users/Strawbally/projects/1
- 할 일은 **이슈**로 만들고(템플릿 사용), 맡은 사람이 Assignees에 본인 지정 → 카드를 `In Progress`로
- PR 본문에 `closes #이슈번호` → 병합되면 이슈 닫힘 + 카드 `Done`

## 🌿 브랜치 전략
- `main` : 항상 실행 가능한 상태 유지. **직접 push 금지**, PR로만 병합
- 작업 브랜치 : `타입/이슈번호-간단한-설명` 형식으로 `main`에서 분기 (예: `feat/12-login-api`)
  - `feat/12-login-api`, `fix/15-crawler-timeout`, `docs/readme`

## 🔁 작업 흐름
```bash
git checkout main
git pull                          # 1. 최신 main 받기
git checkout -b feat/기능이름       # 2. 브랜치 생성
# ... 작업 ...
git add .
git commit -m "feat: 기능 설명"    # 3. 커밋
git push -u origin feat/기능이름    # 4. push
```
5. GitHub에서 Pull Request 생성 → 확인 후 **Squash and merge** (승인 불필요)
6. 병합 후 로컬 정리: `git checkout main && git pull && git branch -d feat/기능이름`

## ✍️ 커밋 메시지 규칙
| 타입 | 의미 |
|------|------|
| `feat` | 새 기능 |
| `fix` | 버그 수정 |
| `refactor` | 동작 변화 없는 코드 개선 |
| `docs` | 문서 |
| `chore` | 설정, 패키지 등 기타 |

## ⚠️ 주의사항
- API 키·비밀번호는 `.env`에만 넣고 절대 커밋하지 않기
- 큰 데이터/모델 파일은 git 대신 드라이브 공유
- 충돌 줄이기: 작업 시작 전 항상 `git pull`, PR은 작게 자주
