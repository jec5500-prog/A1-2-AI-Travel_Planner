# app.py
import os
import json
import argparse
import requests
from datetime import datetime
from dotenv import load_dotenv

# 최신 구글 제미나이 SDK 임포트
from google import genai
from google.genai import types

# ---------------------------------------------------------
# [학습 목표 4] API 키 관리(보안) 
# 보안 및 유지보수를 위해 환경변수(.env)에서 API 키를 불러옵니다.
# 코드를 깃허브 등에 공유할 때 키가 유출되는 것을 막기 위한 필수 작업입니다.
# ---------------------------------------------------------
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
KAKAO_API_KEY = os.getenv("KAKAO_API_KEY")

def check_env_keys():
    """
    프로그램 시작 전, 필수 API 키가 제대로 설정되었는지 검증합니다.
    Fail-Fast(빠른 실패) 원칙: 문제가 있다면 로직을 시작하기 전에 즉시 알려줍니다.
    """
    missing_keys = []
    if not GEMINI_API_KEY: missing_keys.append("GEMINI_API_KEY")
    if not KAKAO_API_KEY: missing_keys.append("KAKAO_API_KEY")
    
    if missing_keys:
        print("❌ [오류] 환경변수에 다음 API 키가 설정되지 않았습니다:", ", ".join(missing_keys))
        exit(1) # 에러 코드 1을 반환하며 프로그램 강제 종료

# ---------------------------------------------------------
# [학습 목표 2] LLM 출력 결과를 구조화(JSON)하여 다음 단계로 넘기기
# ---------------------------------------------------------
def get_recommendation_from_llm(date_str, retry=False):
    """
    1단계: 사용자가 입력한 날짜를 바탕으로 LLM에게 여행지 추천을 요청합니다.
    중요: 다음 단계(지도 검색)에서 이 데이터를 코드로 읽어야 하므로,
    반드시 LLM이 일반 텍스트가 아닌 'JSON 형식'으로만 대답하도록 강제합니다.
    """
    print(f"🤖 [LLM] {date_str} 기준 추천 여행지를 분석 중입니다...")
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    # 프롬프트 엔지니어링: JSON 스키마를 명확히 제시하여 환각(Hallucination) 방지
    prompt = f"""
    당신은 한국 여행 전문가입니다. {date_str} 날짜에 한국에서 여행하기 가장 좋은 도시 1곳을 추천해주세요.
    반드시 아래 JSON 스키마에 맞춰서 응답해야 합니다. 다른 인사말이나 설명은 절대 넣지 마세요.
    {{
        "recommended_city": "도시이름 (예: 강릉, 제주)",
        "weather": "해당 시기의 일반적인 날씨 요약",
        "events": ["행사나 축제 후보1", "후보2"],
        "reason": "이 시기에 이 도시를 추천하는 근거 2~4문장"
    }}
    """
    
    try:
        # response_mime_type="application/json"을 통해 응답을 JSON으로 강제함
        response = client.models.generate_content(
            model='gemini-3.6-flash',
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json")
        )
        return json.loads(response.text) # 텍스트를 파이썬 딕셔너리 객체로 변환하여 반환
    
    except json.JSONDecodeError as e:
        # LLM이 규칙을 어기고 텍스트를 섞어 보냈을 경우 1회 재시도 (오류 복구 로직)
        if not retry:
            print("⚠️ [경고] LLM 응답이 올바른 JSON이 아닙니다. 1회 재시도합니다.")
            return get_recommendation_from_llm(date_str, retry=True)
        else:
            raise Exception("LLM 응답 JSON 파싱 최종 실패") from e

# ---------------------------------------------------------
# [학습 목표 1] REST API 요청/응답 구조 (HTTP GET)
# ---------------------------------------------------------
def search_restaurants_kakao(city):
    """
    2단계: 1단계에서 LLM이 추천해준 도시(city)를 바탕으로 카카오 API를 호출합니다.
    단순 조회이므로 HTTP GET 메서드를 사용하며, 인증키는 Headers에 담아 보냅니다.
    """
    print(f"🗺️  [지도 API] '{city}' 지역의 맛집을 검색 중입니다...")
    
    url = "https://dapi.kakao.com/v2/local/search/keyword.json"
    headers = {"Authorization": f"KakaoAK {KAKAO_API_KEY}"} # API 인증 방식
    params = {"query": f"{city} 맛집", "size": 5}           # 검색어 및 결과 개수 설정
    
    restaurants = []
    error_msg = None
    
    try:
        response = requests.get(url, headers=headers, params=params, timeout=5)
        response.raise_for_status() # HTTP 4xx, 5xx 에러가 발생하면 즉시 예외(Exception) 발생
        
        # 카카오 API 응답 JSON에서 필요한 데이터만 추출(파싱)하여 리스트에 담음
        data = response.json()
        for doc in data.get("documents", []):
            restaurants.append({
                "name": doc.get("place_name"),
                "address": doc.get("road_address_name") or doc.get("address_name"),
                "category": doc.get("category_name")
            })
            
    # [학습 목표 3] 외부 API 실패 대응 (Graceful Degradation)
    except requests.exceptions.RequestException as e:
        # 카카오 API 통신 실패 시 프로그램을 죽이지 않고, 맛집 리스트를 비워둔 채 진행
        error_msg = f"Kakao API 통신 오류: {str(e)}"
        print(f"⚠️ [경고] 맛집 검색 실패. 리포트는 맛집 없이 계속 생성됩니다. ({error_msg})")
        
    return restaurants, error_msg

def generate_final_report_llm(date_str, llm_data, restaurants):
    """
    3단계: 1단계 데이터(지역, 날씨) + 2단계 데이터(맛집 리스트)를 조합하여
    LLM에게 최종 마크다운(Markdown) 리포트 생성을 지시합니다.
    """
    print(f"📝 [LLM] 최종 여행 리포트를 작성 중입니다...")
    client = genai.Client(api_key=GEMINI_API_KEY)
    
    restaurant_text = json.dumps(restaurants, ensure_ascii=False) if restaurants else "데이터 없음"
        
    prompt = f"""
    [기본 정보]
    - 여행 날짜: {date_str} / 추천 지역: {llm_data.get('recommended_city')}
    - 추천 이유: {llm_data.get('reason')} / 날씨: {llm_data.get('weather')}
    
    [맛집 정보]
    {restaurant_text}
    
    위 데이터를 바탕으로 멋진 Markdown 여행 리포트를 작성해주세요. 맛집 데이터가 '데이터 없음'이면 표기 생략.
    """
    response = client.models.generate_content(model='gemini-3.6-flash', contents=prompt)
    return response.text

def main():
    # CLI 인자값(Argument) 처리
    parser = argparse.ArgumentParser()
    parser.add_argument("-date", required=True, help="여행 날짜 입력 (형식: YYYY-MM-DD)")
    args = parser.parse_args()

    # 입력값 검증 (올바른 날짜 포맷인지 확인)
    try:
        target_date = datetime.strptime(args.date, "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError:
        print("❌ [오류] 날짜 형식이 올바르지 않습니다. (예: 2026-10-15)")
        exit(1)

    check_env_keys()
    os.makedirs("results", exist_ok=True)
    
    raw_json_path = f"results/raw_data_{target_date}.json"
    report_md_path = f"results/trip_report_{target_date}.md"
    errors = []
    
    # [보너스 목표] 결과 캐싱 적용
    # 같은 날짜로 다시 실행할 경우, 불필요한 API 비용 및 시간 낭비를 막기 위해 기존 파일을 재활용
    if os.path.exists(raw_json_path):
        print(f"💡 [캐시] 기존 검색 기록을 발견하여 API 호출을 절약합니다.")
        with open(raw_json_path, 'r', encoding='utf-8') as f:
            final_data = json.load(f)
        llm_json, restaurants = final_data.get("llm_recommendation", {}), final_data.get("restaurants", [])
    else:
        # 파이프라인 실행: 1차 추천(LLM) -> 맛집 검색(API) -> 통합 데이터 저장
        llm_json = get_recommendation_from_llm(target_date)
        city = llm_json.get("recommended_city", "서울")
        
        restaurants, map_error = search_restaurants_kakao(city)
        if map_error: errors.append(map_error)
            
        final_data = {"date": target_date, "llm_recommendation": llm_json, "restaurants": restaurants, "errors": errors}
        with open(raw_json_path, "w", encoding="utf-8") as f:
            json.dump(final_data, f, ensure_ascii=False, indent=4)

    # 파이프라인 최종 단계: 리포트 생성 및 저장
    report_md = generate_final_report_llm(target_date, llm_json, restaurants)
    if errors:
        report_md += "\n\n---\n### ⚠️ 시스템 경고(Errors)\n"
        for err in errors: report_md += f"- {err}\n"
            
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    print(f"🎉 최종 리포트 저장 완료: {report_md_path}")

if __name__ == "__main__":
    main()