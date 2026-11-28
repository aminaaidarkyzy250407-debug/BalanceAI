import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# BalanceAI MVP — интерфейс для уже обученной модели Random Forest.
# Файл balanceai_model.pkl должен находиться рядом с app.py.

st.set_page_config(
    page_title="BalanceAI",
    page_icon="🌿",
    layout="wide",
)

MODEL_PATH = Path(__file__).parent / "balanceai_model.pkl"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(
            "Не найден файл balanceai_model.pkl. "
            "Сначала сохраните обученную модель из Google Colab "
            "и поместите её рядом с app.py."
        )
        st.stop()
    return joblib.load(MODEL_PATH)

model = load_model()

st.title("🌿 BalanceAI")
st.subheader("Оценка учебной нагрузки и восстановления")
st.caption(
    "Демонстрационный прототип для выявления признаков перегрузки. "
    "Не является медицинской диагностикой."
)

with st.sidebar:
    st.header("📚 Учебная нагрузка")
    deadlines = st.slider("Дедлайны на ближайшие дни", 0, 7, 2)
    study_tasks = st.slider("Количество учебных задач", 1, 11, 4)

    st.header("🌙 Показатели сна")
    sleep_hours = st.slider("Продолжительность сна (часы)", 3.0, 9.0, 7.0, 0.5)
    sleep_quality = st.slider("Качество сна (1 — плохое, 5 — отличное)", 1, 5, 3)
    night_activity = st.slider("Ночная активность (условная шкала)", 0, 5, 1)

    analyze = st.button("Проанализировать состояние", type="primary", use_container_width=True)

ZONE_INFO = {
    "Жёлтая": {
        "icon": "🟡",
        "title": "Низкий риск",
        "recommendation": "Сохраняйте привычный режим, планируйте короткие перерывы и продолжайте следить за самочувствием."
    },
    "Оранжевая": {
        "icon": "🟠",
        "title": "Повышенная нагрузка",
        "recommendation": "Расставьте задачи по срокам и важности, избегайте работы без перерывов и постарайтесь выделить время на восстановление."
    },
    "Красная": {
        "icon": "🔴",
        "title": "Высокий риск перегрузки",
        "recommendation": "Пересмотрите план: сначала выполните только самые срочные задачи, по возможности перенесите необязательные и попросите поддержки."
    },
    "Чёрная": {
        "icon": "⚫",
        "title": "Очень высокий риск перегрузки",
        "recommendation": "Снизьте необязательную нагрузку, уделите приоритетное внимание отдыху и обратитесь за поддержкой к человеку, которому доверяете, или к специалисту."
    }
}

def make_personal_tips(values):
    tips = []
    if values["sleep_hours"] < 6:
        tips.append("Сон короче 6 часов: по возможности запланируйте более ранний отход ко сну.")
    if values["sleep_quality"] <= 2:
        tips.append("Качество сна низкое: попробуйте спокойный режим перед сном и уменьшите использование экрана вечером.")
    if values["deadlines"] >= 4:
        tips.append("Много близких дедлайнов: выпишите сроки и начните с самой срочной задачи.")
    if values["study_tasks"] >= 8:
        tips.append("Большое количество задач: разделите крупные задания на небольшие шаги.")
    if values["night_activity"] >= 4:
        tips.append("Повышенная ночная активность: обратите внимание на условия сна и своё самочувствие.")
    if not tips:
        tips.append("Продолжайте равномерно распределять задачи и сохранять регулярный режим отдыха.")
    return tips[:4]

if analyze:
    student = pd.DataFrame([{
        "deadlines": deadlines,
        "study_tasks": study_tasks,
        "sleep_hours": sleep_hours,
        "sleep_quality": sleep_quality,
        "night_activity": night_activity,
    }])

    # Важно: названия и порядок признаков совпадают с обучающим блокнотом.
    prediction = str(model.predict(student)[0])
    info = ZONE_INFO.get(prediction, {
        "icon": "ℹ️",
        "title": "Результат модели",
        "recommendation": "Обратите внимание на распределение учебной нагрузки и отдых."
    })

    st.divider()
    st.header("Результат анализа")
    left, right = st.columns([1, 2])

    with left:
        st.metric("Определённая зона", f'{info["icon"]} {prediction}')
        st.caption(info["title"])

    with right:
        st.info(info["recommendation"])

    # Вероятности классов модели — это уверенность классификатора,
    # а не клиническая вероятность выгорания.
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(student)[0]
        probability_df = pd.DataFrame({
            "Зона": model.classes_,
            "Оценка модели": probabilities
        }).sort_values("Оценка модели", ascending=False)
        st.subheader("Распределение вероятностей по классам")
        st.bar_chart(probability_df.set_index("Зона"))

    st.subheader("Рекомендации с учётом введённых показателей")
    for tip in make_personal_tips({
        "deadlines": deadlines,
        "study_tasks": study_tasks,
        "sleep_hours": sleep_hours,
        "sleep_quality": sleep_quality,
        "night_activity": night_activity,
    }):
        st.write(f"• {tip}")

    st.caption(
        "Важно: текущая модель обучена на синтетических демонстрационных данных. "
        "Её результат показывает работу прототипа и не подтверждает медицинскую "
        "диагностику или точность выявления выгорания у реальных студентов."
    )
else:
    st.info("Измените показатели в панели слева и нажмите «Проанализировать состояние».")
