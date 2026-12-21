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
```bash
git clone https://github.com/Strawbally/hackathon.git
cd hackathon
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # 필요한 값 채우기
```

## 🌿 브랜치 전략
- `main` : 항상 실행 가능한 상태 유지. **직접 push 금지**, PR로만 병합
- 작업 브랜치 : `타입/간단한-설명` 형식으로 `main`에서 분기
  - `feat/login-api`, `fix/crawler-timeout`, `docs/readme`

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
5. GitHub에서 Pull Request 생성 → 팀원 1명 이상 확인 후 **Squash and merge**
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
