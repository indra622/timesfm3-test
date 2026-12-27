# TimesFM 3 연구 문서

**2026-12-27 정정판**은 연구리포트 v11과 발표 v2다. 36d9afa로 교통 모델을 다시 학습했다. 같은 40회 시험에서 평균 절대 오차는 DCRNN 2.70700 mph, STAEformer 2.85030 mph였다. 7.7절에 수정 전후와 시드별 결과를 실었다. 7.5절의 회귀 모델은 내부 학습 입력에 미래 값이 섞여 해석을 보류했다.

## 현재 버전

- [논문형 연구리포트 v11](<./TimesFM 3 다변량 예측 실증 연구리포트 v11.md>)
- [논문형 연구리포트 v11 PDF](<./TimesFM 3 다변량 예측 실증 연구리포트 v11.pdf>)
- [학술대회 발표 슬라이드 v2 (HTML)](<./slides/TimesFM 3 다변량 예측 실증 발표 v2.html>) / [PDF](<./slides/TimesFM 3 다변량 예측 실증 발표 v2.pdf>)

## 이전 버전

아래 v08부터 v10까지와 발표 v1은 당시 기록이다. 이전 PDF와 발표에는 미래 값이 섞인 학습 결과가 그대로 남아 있다. 교통 모델 수치는 위 정정판을 인용한다. 당시 결과 파일과 가중치는 커밋 `36d9afa`에서 볼 수 있다.

- [논문형 연구리포트 v10](<./TimesFM 3 다변량 예측 실증 연구리포트 v10.md>) / [PDF](<./TimesFM 3 다변량 예측 실증 연구리포트 v10.pdf>) — 보험 응용 함의 절 추가
- [논문형 연구리포트 v09](<./TimesFM 3 다변량 예측 실증 연구리포트 v09.md>) / [PDF](<./TimesFM 3 다변량 예측 실증 연구리포트 v09.pdf>) — 합성 데이터 절(7.1) 재서술
- [논문형 연구리포트 v08](<./TimesFM 3 다변량 예측 실증 연구리포트 v08.md>) / [PDF](<./TimesFM 3 다변량 예측 실증 연구리포트 v08.pdf>)
- [발표 슬라이드 v1](<./slides/TimesFM 3 다변량 예측 실증 발표 v1.html>) / [PDF](<./slides/TimesFM 3 다변량 예측 실증 발표 v1.pdf>)

PDF는 `uv run --with mdit-py-plugins python scripts/build_paper_pdf.py "docs/<paper>.md" "docs/<paper>.pdf" /tmp/paper.html`로 다시 만들 수 있다(headless Chrome, KaTeX CDN 필요).

그림 자산은 [`assets/`](./assets/)에 보관한다. 보고서의 로컬 결과 링크는 프로젝트 루트의 `artifacts/`를 기준으로 한다.
