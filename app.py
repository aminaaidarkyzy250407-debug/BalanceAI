import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo
from supabase import create_client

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

st.title("🌿 BalanceAI")
st.caption("Личный дневник сна и учебной нагрузки")
if "supabase_client" not in st.session_state:
    try:
        st.session_state.supabase_client = create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])
    except Exception:
        st.error("Проверьте SUPABASE_URL и SUPABASE_KEY в Streamlit Secrets.")
        st.stop()
sb = st.session_state.supabase_client
import time as clock

def auth_error(exc):
    code = str(getattr(exc, 'code', '') or '').lower()
    msg = str(exc).lower()
    combined = code + ' ' + msg
    if 'rate_limit' in combined or '429' in combined or 'seconds' in combined:
        st.error('Слишком много запросов. Подождите минимум 60 секунд.')
    elif 'email_not_confirmed' in combined or 'email not confirmed' in combined:
        st.error('Почта не подтверждена. Выберите раздел подтверждения почты.')
    elif 'otp_expired' in combined or 'token' in combined and ('invalid' in combined or 'expired' in combined):
        st.error('Код неверный или истёк. Запросите новый код.')
    elif 'invalid_credentials' in combined or 'invalid login credentials' in combined:
        st.error('Неверная почта или пароль. Проверьте данные или восстановите пароль.')
    elif 'weak_password' in combined or 'password should' in combined:
        st.error('Пароль слишком простой. Используйте не менее 8 символов.')
    elif 'smtp' in combined or 'sending' in combined or '534' in combined:
        st.error('Не удалось отправить письмо. Обратитесь к администратору сайта.')
    else:
        st.error('Не удалось выполнить запрос. Попробуйте позже. Если ошибка повторяется, обратитесь к администратору.')

def send_allowed(email):
    key = email.lower()
    sent = st.session_state.setdefault('email_requests', {})
    if clock.monotonic() - sent.get(key, -1000) < 60:
        st.warning('Подождите 60 секунд перед повторной отправкой.')
        return False
    sent[key] = clock.monotonic()
    return True

def login_success(result):
    if result.session:
        st.session_state.logged_in = True
        st.rerun()
    else:
        st.info('Теперь войдите с электронной почтой и паролем.')

if st.session_state.get('recovering'):
    st.subheader('Новый пароль')
    with st.form('new_password'):
        new = st.text_input('Новый пароль', type='password')
        repeat = st.text_input('Повторите пароль', type='password')
        change = st.form_submit_button('Сохранить пароль')
    if change:
        if len(new) < 8 or new != repeat:
            st.error('Пароли должны совпадать и содержать не менее 8 символов.')
        else:
            try:
                sb.auth.update_user({'password': new})
                sb.auth.sign_out()
                st.session_state.clear()
                st.session_state.auth_notice = 'Пароль изменён. Войдите с новым паролем.'
                st.rerun()
            except Exception as exc:
                auth_error(exc)
    if st.button('Отмена восстановления'):
        try:
            sb.auth.sign_out()
        except Exception:
            pass
        st.session_state.clear()
        st.rerun()
    st.stop()

if not st.session_state.get('logged_in'):
    if st.session_state.get('auth_notice'):
        st.success(st.session_state.pop('auth_notice'))
    mode = st.radio('Личный кабинет', ['Вход', 'Регистрация', 'Подтверждение почты', 'Забыли пароль?'], key='auth_mode')
    email = st.text_input('Электронная почта', key='auth_email').strip().lower()
    if mode in ('Вход', 'Регистрация'):
        with st.form('auth'):
            password = st.text_input('Пароль', type='password')
            submitted = st.form_submit_button('Войти' if mode == 'Вход' else 'Создать аккаунт')
        if submitted:
            if '@' not in email or not password:
                st.error('Введите почту и пароль.')
            elif mode == 'Регистрация' and len(password) < 8:
                st.error('Используйте пароль не менее 8 символов.')
            else:
                try:
                    if mode == 'Вход':
                        login_success(sb.auth.sign_in_with_password({'email': email, 'password': password}))
                    elif send_allowed(email):
                        result = sb.auth.sign_up({'email': email, 'password': password})
                        if result.session:
                            login_success(result)
                        else:
                            st.success('Если регистрация доступна, код отправлен. Откройте раздел «Подтверждение почты».')
                except Exception as exc:
                    auth_error(exc)
    else:
        recovery = mode == 'Забыли пароль?'
        st.caption('Введите шестизначный код из последнего письма. Не сообщайте его другим людям.')
        if st.button('Отправить код' if recovery else 'Отправить код повторно'):
            if '@' not in email:
                st.error('Введите электронную почту.')
            elif send_allowed(email):
                try:
                    if recovery:
                        sb.auth.reset_password_for_email(email)
                    else:
                        sb.auth.resend({'type': 'signup', 'email': email})
                    st.success('Если аккаунт подходит для этой операции, письмо отправлено.')
                except Exception as exc:
                    auth_error(exc)
        with st.form('verify_code'):
            token = st.text_input('Код из письма', max_chars=8)
            verify = st.form_submit_button('Подтвердить код')
        if verify:
            if '@' not in email or len(token) not in (6, 8) or not token.isascii() or not token.isdigit():
                st.error('Введите почту и код из письма.')
            else:
                try:
                    result = sb.auth.verify_otp({'email': email, 'token': token, 'type': 'recovery' if recovery else 'email'})
                    if recovery:
                        if result.session:
                            st.session_state.recovering = True
                            st.rerun()
                        else:
                            st.error('Не удалось открыть сессию восстановления. Запросите новый код.')
                    else:
                        login_success(result)
                except Exception as exc:
                    auth_error(exc)
    st.stop()
try:
    user = sb.auth.get_user().user
    if not user:
        raise ValueError("No user")
except Exception:
    st.session_state.pop("logged_in", None)
    st.session_state.pop("supabase_client", None)
    st.rerun()
with st.sidebar:
    st.caption(user.email)
    if st.button("Выйти из аккаунта"):
        try:
            sb.auth.sign_out()
        except Exception:
            pass
        st.session_state.clear()
        st.rerun()
page = st.radio("Раздел", ["🌙 Трекер сна", "📚 Анализ ИИ"], horizontal=True)
if page == "🌙 Трекер сна":
    today = datetime.now(ZoneInfo("Asia/Almaty")).date()
    st.header("Ваш сон")
    with st.form("sleep"):
        day = st.date_input("Дата отхода ко сну", today - timedelta(days=1), max_value=today)
        a,b = st.columns(2)
        bed = a.time_input("Время засыпания", time(23,0))
        wake = b.time_input("Время пробуждения", time(7,0))
        quality = st.slider("Качество сна", 1, 5, 3)
        awakenings = st.number_input("Ночные пробуждения", 0, 100, 0)
        save = st.form_submit_button("Сохранить запись", type="primary")
    if save:
        start = datetime.combine(day, bed)
        finish = datetime.combine(day, wake)
        if finish < start:
            finish += timedelta(days=1)
        hours = round((finish-start).total_seconds()/3600, 2)
        if hours <= 0 or finish > datetime.now(ZoneInfo("Asia/Almaty")).replace(tzinfo=None):
            st.error("Проверьте время: сон должен быть завершён, а время начала и окончания — различаться.")
        else:
            try:
                row = dict(user_id=user.id, sleep_date=day.isoformat(), bedtime=bed.isoformat(), wake_time=wake.isoformat(), duration_hours=hours, sleep_quality=quality, awakenings=int(awakenings))
                existing = sb.table("sleep_logs").select("id").eq("user_id",user.id).eq("sleep_date",day.isoformat()).execute().data
                if existing:
                    sb.table("sleep_logs").update(row).eq("user_id",user.id).eq("id",existing[0]["id"]).execute()
                else:
                    sb.table("sleep_logs").insert(row).execute()
                st.success("Запись сохранена. Повторный ввод за ту же дату обновляет запись.")
            except Exception:
                st.error("Не удалось сохранить запись. Проверьте таблицу и политики RLS.")
    st.subheader("Последние 7 ночей")
    last = today - timedelta(days=1)
    first = last - timedelta(days=6)
    try:
        rows = sb.table("sleep_logs").select("*").eq("user_id",user.id).gte("sleep_date",first.isoformat()).lte("sleep_date",last.isoformat()).order("sleep_date").execute().data
        if rows:
            df = pd.DataFrame(rows).drop_duplicates("sleep_date", keep="last")
            df["duration_hours"] = pd.to_numeric(df["duration_hours"])
            a,b,c = st.columns(3)
            a.metric("Средний сон", f"{df.duration_hours.mean():.1f} ч")
            b.metric("Записано ночей", f"{len(df)}/7")
            c.metric("Среднее качество", f"{df.sleep_quality.mean():.1f}/5")
            chart = df.set_index("sleep_date")[["duration_hours"]].reindex([(first+timedelta(days=i)).isoformat() for i in range(7)])
            st.bar_chart(chart.rename(columns={"duration_hours":"Часы сна"}))
            st.caption("Пропуски — ночи без записи. Длительность рассчитывается по времени засыпания и пробуждения, без вычитания времени бодрствования ночью.")
            st.dataframe(df[["sleep_date","bedtime","wake_time","duration_hours","sleep_quality","awakenings"]].rename(columns={"sleep_date":"Дата","bedtime":"Засыпание","wake_time":"Пробуждение","duration_hours":"Часы","sleep_quality":"Качество","awakenings":"Пробуждения"}), hide_index=True)
        else:
            st.info("Добавьте первую запись о сне за последние семь завершённых ночей.")
    except Exception:
        st.error("Не удалось загрузить историю сна.")
    st.stop()

model = load_model()
st.subheader("Оценка учебной нагрузки и восстановления")
st.caption("Демонстрационная модель на синтетических данных. Не медицинская диагностика.")

with st.container():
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
    st.info("Измените показатели выше и нажмите «Проанализировать состояние».")
