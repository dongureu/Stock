import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime

# ------------------------------
# 기본 페이지 설정
# ------------------------------
st.set_page_config(page_title="주식 MDD(최대 낙폭) 비교 대시보드", layout="wide")

st.title("📉 주식 최대 낙폭(MDD) 비교 대시보드 (상장 이후 전체 기간)")
st.caption(
    "Yahoo Finance(yfinance) 데이터를 기반으로, 각 종목이 상장된 이후 "
    "Yahoo Finance가 보유한 전체 기간의 최대 낙폭(MDD)과 현재 낙폭을 계산합니다."
)
st.caption(
    "⚠️ 참고: '상장 이후'는 Yahoo Finance가 실제로 데이터를 제공하는 가장 오래된 날짜를 기준으로 합니다. "
    "일부 종목은 실제 상장일보다 Yahoo Finance 제공 데이터 시작일이 늦을 수 있습니다."
)

# ------------------------------
# 사용자 입력
# ------------------------------
default_tickers = "AAPL, MSFT, TSLA, NVDA, 005930.KS"
ticker_input = st.text_input(
    "티커를 쉼표(,)로 구분하여 입력하세요 (예: AAPL, MSFT, TSLA, NVDA, 005930.KS)",
    value=default_tickers,
)

run_button = st.button("🔍 MDD 계산하기", type="primary")


# ------------------------------
# MDD 계산 함수 (상장 이후 전체 기간 기준)
# ------------------------------
def calc_mdd_for_ticker(ticker: str, close: pd.Series) -> dict:
    """단일 종목의 상장 이후 전체 종가 시리즈를 받아 MDD 관련 지표를 계산"""
    close = close.dropna()
    if close.empty or len(close) < 2:
        return {
            "종목(Ticker)": ticker,
            "데이터 시작일": None,
            "현재가": np.nan,
            "전체 기간 최고가": np.nan,
            "최고가 날짜": None,
            "전체 기간 최저가": np.nan,
            "최저가 날짜": None,
            "전체 기간 MDD(%)": np.nan,
            "MDD 시작일(고점)": None,
            "MDD 종료일(저점)": None,
            "현재 낙폭(%)": np.nan,
            "비고": "데이터 없음",
        }

    # 누적 최고가 (Running Max) - 상장 이후 전체 기간 기준
    running_max = close.cummax()
    # 일별 낙폭(Drawdown)
    drawdown = (close - running_max) / running_max * 100.0

    # 상장 이후 전체 기간 중 최대 낙폭 (가장 낮은 음수)
    mdd_value = drawdown.min()
    mdd_end_date = drawdown.idxmin()  # 최저점(종료일)
    # 최저점 이전 구간에서의 최고점 = MDD 시작일
    mdd_start_date = close.loc[:mdd_end_date].idxmax()

    # 상장 이후 전체 기간 내 최고가 / 최저가
    period_high = close.max()
    period_high_date = close.idxmax()
    period_low = close.min()
    period_low_date = close.idxmin()

    # 현재가 및 현재 낙폭 (상장 이후 전체 기간 최고가 대비)
    current_price = close.iloc[-1]
    current_drawdown = (current_price - period_high) / period_high * 100.0

    return {
        "종목(Ticker)": ticker,
        "데이터 시작일": close.index[0].strftime("%Y-%m-%d"),
        "현재가": round(float(current_price), 2),
        "전체 기간 최고가": round(float(period_high), 2),
        "최고가 날짜": period_high_date.strftime("%Y-%m-%d"),
        "전체 기간 최저가": round(float(period_low), 2),
        "최저가 날짜": period_low_date.strftime("%Y-%m-%d"),
        "전체 기간 MDD(%)": round(float(mdd_value), 2),
        "MDD 시작일(고점)": mdd_start_date.strftime("%Y-%m-%d"),
        "MDD 종료일(저점)": mdd_end_date.strftime("%Y-%m-%d"),
        "현재 낙폭(%)": round(float(current_drawdown), 2),
        "비고": "정상",
    }


@st.cache_data(show_spinner=False, ttl=60 * 30)
def fetch_and_calculate(tickers: list) -> pd.DataFrame:
    """여러 티커를 한 번에 배치 다운로드 후, 상장 이후 전체 기간 MDD 계산"""
    # yfinance 배치(병렬) 다운로드: period="max" -> 각 종목이 보유한 가장 오래된 데이터부터 오늘까지
    raw = yf.download(
        tickers=tickers,
        period="max",
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        threads=True,
        progress=False,
    )

    results = []

    # 티커가 1개일 때와 여러 개일 때 반환되는 DataFrame 구조가 다르므로 분기 처리
    if len(tickers) == 1:
        ticker = tickers[0]
        if "Close" in raw.columns:
            close_series = raw["Close"]
        else:
            close_series = pd.Series(dtype=float)
        results.append(calc_mdd_for_ticker(ticker, close_series))
    else:
        for ticker in tickers:
            try:
                if isinstance(raw.columns, pd.MultiIndex) and ticker in raw.columns.get_level_values(0):
                    close_series = raw[ticker]["Close"]
                else:
                    close_series = pd.Series(dtype=float)
            except Exception:
                close_series = pd.Series(dtype=float)
            results.append(calc_mdd_for_ticker(ticker, close_series))

    return pd.DataFrame(results)


# ------------------------------
# 조건부 서식(Style) 함수
# ------------------------------
def style_negative_red(val, vmin, vmax):
    """마이너스 값이 클수록(음수가 클수록) 붉은색이 진해지는 배경색 적용"""
    if pd.isna(val):
        return ""
    # 값이 작을수록(더 음수일수록) 진한 빨간색, 0에 가까울수록 흰색
    if vmax == vmin:
        ratio = 0
    else:
        ratio = (vmax - val) / (vmax - vmin)  # 0(가장 덜 위험) ~ 1(가장 위험)
        ratio = max(0.0, min(1.0, ratio))
    # 흰색(255,255,255) -> 진한 빨강(180,30,30) 보간
    r = int(255 + (180 - 255) * ratio)
    g = int(255 + (30 - 255) * ratio)
    b = int(255 + (30 - 255) * ratio)
    font_color = "white" if ratio > 0.55 else "black"
    return f"background-color: rgb({r},{g},{b}); color: {font_color};"


# ------------------------------
# 메인 로직
# ------------------------------
if run_button:
    tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip() != ""]

    if not tickers:
        st.warning("최소 1개 이상의 티커를 입력해 주세요.")
    else:
        with st.spinner(f"{len(tickers)}개 종목의 상장 이후 전체 데이터를 조회하고 MDD를 계산 중입니다..."):
            try:
                df = fetch_and_calculate(tickers)
            except Exception as e:
                st.error(f"데이터를 불러오는 중 오류가 발생했습니다: {e}")
                df = pd.DataFrame()

        if df.empty:
            st.warning("결과가 없습니다. 티커를 다시 확인해 주세요.")
        else:
            # 표 출력용 컬럼: 최고가/최저가는 값과 날짜를 하나로 합쳐 표시
            display_df = pd.DataFrame({
                "종목(Ticker)": df["종목(Ticker)"],
                "데이터 시작일": df["데이터 시작일"],
                "현재가": df["현재가"],
                "전체 기간 최고가(날짜)": df.apply(
                    lambda r: f"{r['전체 기간 최고가']} ({r['최고가 날짜']})" if pd.notna(r["전체 기간 최고가"]) else "N/A",
                    axis=1,
                ),
                "전체 기간 최저가(날짜)": df.apply(
                    lambda r: f"{r['전체 기간 최저가']} ({r['최저가 날짜']})" if pd.notna(r["전체 기간 최저가"]) else "N/A",
                    axis=1,
                ),
                "전체 기간 MDD(%)": df["전체 기간 MDD(%)"],
                "MDD 기간(고점→저점)": df.apply(
                    lambda r: f"{r['MDD 시작일(고점)']} → {r['MDD 종료일(저점)']}"
                    if r["MDD 시작일(고점)"] else "N/A",
                    axis=1,
                ),
                "현재 낙폭(%)": df["현재 낙폭(%)"],
            })

            st.subheader("📊 종목별 상장 이후 전체 기간 MDD 비교 결과")
            st.write(f"기준일: {datetime.now().strftime('%Y-%m-%d')} / 조회 기간: 상장(데이터 제공 시작) 이후 전체")

            # 위험도 색상 적용 범위 계산 (0은 무낙폭, 음수일수록 위험)
            mdd_min = df["전체 기간 MDD(%)"].min()
            mdd_max = 0.0
            cd_min = df["현재 낙폭(%)"].min()
            cd_max = 0.0

            styled = (
                display_df.style
                .applymap(lambda v: style_negative_red(v, mdd_min, mdd_max), subset=["전체 기간 MDD(%)"])
                .applymap(lambda v: style_negative_red(v, cd_min, cd_max), subset=["현재 낙폭(%)"])
                .format({"현재가": "{:.2f}", "전체 기간 MDD(%)": "{:.2f}", "현재 낙폭(%)": "{:.2f}"})
            )

            st.dataframe(styled, use_container_width=True, height=(len(display_df) + 1) * 35 + 10)

            st.markdown(
                """
                **📌 컬럼 설명**
                - **데이터 시작일**: Yahoo Finance가 해당 종목의 데이터를 제공하는 가장 오래된 날짜(상장일의 근사치).
                - **전체 기간 MDD(%)**: 데이터 시작일부터 오늘까지 발생한 최대 낙폭(고점 대비 최저점까지 하락률). 음수가 클수록(진한 빨강) 역사적으로 가장 크게 하락했던 종목입니다.
                - **현재 낙폭(%)**: 상장 이후 전체 기간 최고가 대비 현재가의 하락률. 0%에 가까우면 역대 신고가 근처, 음수가 클수록(진한 빨강) 역대 최고점 대비 많이 하락한 상태입니다.
                - **MDD 기간(고점→저점)**: MDD가 발생하기 시작한 고점 날짜와 최저점을 찍은 종료일입니다.
                """
            )

            with st.expander("원본 상세 데이터 보기"):
                st.dataframe(df, use_container_width=True)
else:
    st.info("좌측 상단 입력창에 티커를 입력한 뒤 'MDD 계산하기' 버튼을 눌러주세요.")
