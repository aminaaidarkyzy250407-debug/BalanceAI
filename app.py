"""BalanceAI — учебный прототип мониторинга сна и нагрузки.

Модель обучена на синтетических данных и не предназначена для медицинской диагностики.
Персональные записи доступны только авторизованному владельцу через Supabase RLS.
"""
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import time as clock

import joblib
import pandas as pd
import streamlit as st
from supabase import create_client

st.set_page_config(
    page_title="BalanceAI • баланс учёбы и сна",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "balanceai_model.pkl"
TIMEZONE = ZoneInfo("Asia/Almaty")
FEATURES = ["deadlines", "study_tasks", "sleep_hours", "sleep_quality", "night_activity"]
ZONES = {
    "Жёлтая": ("🟡", "Низкая учебная нагрузка",
                 "Поддерживайте привычный режим и продолжайте планировать отдых."),
    "Оранжевая": ("🟠", "Повышенная нагрузка",
                  "Распределите задачи по важности и оставьте время на восстановление."),
    "Красная": ("🔴", "Высокая нагрузка",
                "Сосредоточьтесь на самых срочных задачах, по возможности сократите дополнительные."),
    "Чёрная": ("⚫", "Очень высокая нагрузка",
                "Пересмотрите нагрузку, отдохните и при необходимости попросите поддержки."),
}


@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Файл balanceai_model.pkl отсутствует в репозитории.")
    return joblib.load(MODEL_PATH)


def get_client():
    """Один Supabase-клиент на сессию браузера, никогда не общий на всех пользователей."""
    if "sb_client" not in st.session_state:
        try:
            st.session_state.sb_client = create_client(
                st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"]
            )
        except Exception:
            return None
    return st.session_state.sb_client


def local_today():
    return datetime.now(TIMEZONE).date()


def duration_hours(day, bedtime, wake_time):
    """Дата соответствует вечеру засыпания, пробуждение может быть на следующий день."""
    begin = datetime.combine(day, bedtime)
    end = datetime.combine(day, wake_time)
    if end <= begin:
        end += timedelta(days=1)
    hours = (end - begin).total_seconds() / 3600
    return begin, end, round(hours, 2)


def check_sleep(day, bed, wake):
    begin, end, hours = duration_hours(day, bed, wake)
    if hours < 0.5 or hours > 16:
        return None, "Укажите реалистичную продолжительность сна от 30 минут до 16 часов."
    if end > datetime.now(TIMEZONE).replace(tzinfo=None):
        return None, "Время пробуждения ещё не наступило."
    return hours, None


def format_hours(value):
    minutes = int(round(float(value) * 60))
    return f"{minutes // 60} ч {minutes % 60:02d} мин"


def demo_rows():
    """Явно вымышленные данные, не сохраняются в БД."""
    today = local_today()
    durations = [7.4, 6.2, 8.0, 7.1, 5.8, 8.5, 7.7, 6.9, 7.3, 8.1, 6.5, 7.8, 7.2, 8.3]
    rows = []
    for i, hours in enumerate(durations):
        day = today - timedelta(days=len(durations) - i)
        # В демо время засыпания должно совпадать с показанной длительностью сна.
        end = datetime.combine(day + timedelta(days=1), time(7, 0))
        begin = end - timedelta(minutes=round(hours * 60))
        rows.append({
            "id": i + 1, "sleep_date": day.isoformat(),
            "bedtime": begin.strftime("%H:%M"), "wake_time": "07:00",
            "duration_hours": hours,
            "sleep_quality": [3, 4, 5, 4, 2, 5, 4][i % 7],
            "awakenings": i % 3,
        })
    return rows


def fetch_sleep(sb, user_id, days=30):
    first = (local_today() - timedelta(days=days - 1)).isoformat()
    response = (
        sb.table("sleep_logs")
        .select("id,sleep_date,bedtime,wake_time,duration_hours,sleep_quality,awakenings")
        .eq("user_id", user_id)
        .gte("sleep_date", first)
        .lte("sleep_date", local_today().isoformat())
        .order("sleep_date")
        .execute()
    )
    return response.data or []


def row_dataframe(rows):
    if not rows:
        return pd.DataFrame(columns=[
            "sleep_date", "bedtime", "wake_time",
            "duration_hours", "sleep_quality", "awakenings"
        ])
    df = pd.DataFrame(rows).drop_duplicates("sleep_date", keep="last")
    df["sleep_date"] = pd.to_datetime(df["sleep_date"])
    for col in ["duration_hours", "sleep_quality", "awakenings"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values("sleep_date")


def auth_error_message(exc):
    code = str(getattr(exc, "code", "") or "").lower()
    msg = str(exc).lower()
    value = f"{code} {msg}"
    if "rate_limit" in value or "429" in value or "seconds" in value:
        return "Слишком много попыток. Подождите немного перед новым запросом."
    if "email_not_confirmed" in value or "email not confirmed" in value:
        return "Почта не подтверждена. Откройте вкладку «Подтвердить почту»."
    if "otp_expired" in value or ("token" in value and ("invalid" in value or "expired" in value)):
        return "Код неверный, устарел или уже использован. Запросите новое письмо."
    if "invalid_credentials" in value or "invalid login credentials" in value:
        return "Неверная почта или пароль. Проверьте данные или восстановите пароль."
    if "already_registered" in value or "already registered" in value:
        return "Такой аккаунт уже существует. Попробуйте войти."
    if "weak_password" in value or "password should" in value:
        return "Пароль слишком простой. Попробуйте более сложный пароль."
    if "smtp" in value or "sending" in value or "534" in value:
        return "Сервис отправки почты временно недоступен. Сообщите администратору."
    if "network" in value or "connect" in value or "timeout" in value:
        return "Нет связи с Supabase. Проверьте интернет и повторите попытку."
    if "invalid api key" in value or "invalid jwt" in value:
        return "Ошибка подключения к Supabase. Администратору нужно проверить ключ приложения."
    if "signup_disabled" in value or "signups not allowed" in value:
        return "Регистрация временно отключена в настройках Supabase."
    # Не показываем необработанный текст исключения: он может включать личные данные.
    error_type = type(exc).__name__
    status = str(getattr(exc, "status", "") or getattr(exc, "status_code", "") or "")
    safe_code = str(getattr(exc, "code", "") or "")
    print(
        f"[BalanceAI auth] {error_type}; status={status[:12]}; code={safe_code[:80]}",
        flush=True,
    )
    marker = f"Код: {safe_code[:60]}" if safe_code else f"Тип: {error_type}"
    if status:
        marker += f", HTTP {status[:12]}"
    return (
        "Не удалось войти. " + marker +
        ". Проверьте статус учётной записи в Supabase → Authentication → Users. "
        "Если ошибка повторяется, сообщите её код администратору."
    )


def allowed_to_send(email):
    """Ограничение удобства интерфейса; серверные лимиты устанавливает Supabase."""
    previous = st.session_state.get("last_mail", {})
    remaining = 60 - (clock.monotonic() - previous.get(email.lower(), -1000))
    if remaining > 0:
        st.warning(f"Повторная отправка будет доступна через {int(remaining) + 1} сек.")
        return False
    return True


def mark_sent(email):
    requests = st.session_state.setdefault("last_mail", {})
    requests[email.lower()] = clock.monotonic()


def login_success(result):
    if result.session:
        st.session_state["logged_in"] = True
        st.rerun()
    st.info("Проверьте подтверждение электронной почты и затем войдите с паролем.")


def render_auth(sb):
    left, right = st.columns([1.7, 1], gap="large")
    with left:
        st.markdown("### Личный кабинет")
        st.caption("Каждый пользователь видит только свои записи сна.")
        mode = st.radio(
            "Действие",
            ["Вход", "Регистрация", "Подтвердить почту", "Восстановить пароль"],
            horizontal=True,
            key="auth_choice",
        )
        initial_email = st.session_state.get("pending_email", "")

        if mode in ("Вход", "Регистрация"):
            with st.form("login_register"):
                email = st.text_input("Электронная почта", value=initial_email).strip().lower()
                password = st.text_input("Пароль", type="password")
                submitted = st.form_submit_button(
                    "Войти" if mode == "Вход" else "Создать аккаунт",
                    type="primary",
                    use_container_width=True,
                )
            if submitted:
                if "@" not in email or not password:
                    st.error("Введите почту и пароль.")
                elif mode == "Регистрация" and len(password) < 8:
                    st.error("Придумайте пароль не короче 8 символов.")
                else:
                    try:
                        if mode == "Вход":
                            login_success(sb.auth.sign_in_with_password({
                                "email": email, "password": password
                            }))
                        elif allowed_to_send(email):
                            answer = sb.auth.sign_up({
                                "email": email, "password": password
                            })
                            st.session_state.pending_email = email
                            mark_sent(email)
                            if answer.session:
                                login_success(answer)
                            else:
                                st.success(
                                    "Письмо отправлено (если регистрация допустима). "
                                    "Перейдите во вкладку «Подтвердить почту»."
                                )
                    except Exception as exc:
                        st.error(auth_error_message(exc))
        else:
            recovery = mode == "Восстановить пароль"
            st.caption("Введите код из последнего письма. В Supabase он может содержать 6 или 8 цифр.")
            with st.form("send_email"):
                email = st.text_input("Электронная почта", value=initial_email).strip().lower()
                send = st.form_submit_button(
                    "Получить код для смены пароля" if recovery else "Отправить код повторно"
                )
            if send:
                if "@" not in email:
                    st.error("Укажите корректную почту.")
                elif allowed_to_send(email):
                    try:
                        if recovery:
                            sb.auth.reset_password_for_email(email)
                        else:
                            sb.auth.resend({"type": "signup", "email": email})
                        st.session_state.pending_email = email
                        mark_sent(email)
                        st.success("Если аккаунт подходит для операции, письмо отправлено.")
                    except Exception as exc:
                        st.error(auth_error_message(exc))

            with st.form("verify_email"):
                token = st.text_input("Код из письма", max_chars=8).strip()
                confirmed = st.form_submit_button("Подтвердить код", type="primary")
            if confirmed:
                if "@" not in email or len(token) not in (6, 8) or not token.isascii() or not token.isdigit():
                    st.error("Введите почту и полный код из письма (6 или 8 цифр).")
                else:
                    try:
                        response = sb.auth.verify_otp({
                            "email": email, "token": token,
                            "type": "recovery" if recovery else "email",
                        })
                        if recovery:
                            if response.session:
                                st.session_state["recovering"] = True
                                st.rerun()
                            else:
                                st.error("Не получена сессия для смены пароля. Запросите код снова.")
                        else:
                            login_success(response)
                    except Exception as exc:
                        st.error(auth_error_message(exc))

    with right:
        st.info(
            "🔐 **Как войти впервые**\n\n"
            "1. Зарегистрируйтесь с почтой и паролем.\n\n"
            "2. Получите код и откройте «Подтвердить почту».\n\n"
            "3. Введите код из последнего письма.\n\n"
            "4. Если почта уже подтверждена, просто войдите."
        )


def render_recovery(sb):
    st.subheader("🔑 Установите новый пароль")
    st.info("Код подтверждён. Придумайте новый пароль.")
    with st.form("set_password"):
        first = st.text_input("Новый пароль", type="password")
        second = st.text_input("Повторите пароль", type="password")
        submit = st.form_submit_button("Сохранить новый пароль", type="primary")
    if submit:
        if len(first) < 8 or first != second:
            st.error("Пароли должны совпадать и содержать не менее 8 символов.")
        else:
            try:
                sb.auth.update_user({"password": first})
                sb.auth.sign_out()
                st.session_state.clear()
                st.session_state["auth_notice"] = "Пароль изменён. Теперь войдите с ним."
                st.rerun()
            except Exception as exc:
                st.error(auth_error_message(exc))
    if st.button("Отмена"):
        try:
            sb.auth.sign_out()
        except Exception:
            pass
        st.session_state.clear()
        st.rerun()


def render_home(rows, demo):
    st.subheader("Добро пожаловать!")
    st.write("Следи за своим сном, заданиями и учебной нагрузкой в одном месте.")
    df = row_dataframe(rows)
    seven = df[df["sleep_date"] >= pd.Timestamp(local_today() - timedelta(days=6))]
    st.markdown('<div class="section-kicker">Неделя в цифрах</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric("Средний сон", format_hours(seven.duration_hours.mean()) if not seven.empty else "—")
    b.metric("Ночей с записью", f"{len(seven)} / 7")
    c.metric("Качество сна", f"{seven.sleep_quality.mean():.1f} / 5" if not seven.empty else "—")
    st.markdown("#### Динамика сна")
    if seven.empty:
        st.info("Добавьте запись сна, чтобы увидеть график.")
    else:
        days = [
            (local_today() - timedelta(days=offset)).isoformat()
            for offset in range(6, -1, -1)
        ]
        chart = (
            seven.assign(day_key=seven.sleep_date.dt.strftime("%Y-%m-%d"))
            .set_index("day_key")[["duration_hours"]]
            .reindex(days)
            .rename(columns={"duration_hours": "Часы сна"})
        )
        st.bar_chart(chart, height=260, color="#a78bfa")
        st.caption("Фиолетовые столбцы показывают часы сна. Пустые дни — нет записи.")
    stats = portal_stats()
    st.markdown('<div class="section-kicker">Связь с учебным порталом</div>', unsafe_allow_html=True)
    st.markdown("#### Учебная нагрузка (демо)")
    left, right = st.columns(2)
    left.metric("Горящие дедлайны (7 дней)", stats["actual_due"])
    right.metric("Активные задания", stats["actual_tasks"])
    st.info(
        "🔗 Данные синхронизированы с симуляцией учебного портала. "
        "Измените задания в портале — и показатели автоматически изменятся здесь и в «Анализ ИИ»."
    )
    st.markdown("#### Что можно сделать сегодня")
    st.info("🌙 Запишите сон за прошлую ночь, а затем посмотрите анализ учебной нагрузки.")
    if demo:
        st.caption("Сейчас включён демонстрационный режим: все показатели вымышленные.")
    else:
        st.caption("Записи хранятся в Supabase. Доступ к ним должен ограничиваться политиками RLS.")


def render_sleep(sb, user, rows, demo):
    st.subheader("🌙 Трекер сна")
    st.caption("Записывайте время сна вручную. Это дневник, а не измерение фаз сна умными часами.")
    if demo:
        st.info("Демонстрационный режим: показаны вымышленные данные. Для сохранения войдите в аккаунт.")

    with st.expander("➕ Добавить запись о сне", expanded=not rows):
        with st.form("add_sleep"):
            day = st.date_input("Дата засыпания", local_today() - timedelta(days=1), max_value=local_today())
            a, b = st.columns(2)
            bed = a.time_input("Когда заснули", time(23, 0), step=900)
            wake = b.time_input("Когда проснулись", time(7, 0), step=900)
            quality = st.slider("Качество сна", 1, 5, 3, help="Ваша субъективная оценка")
            awakenings = st.number_input("Сколько раз просыпались", min_value=0, max_value=30, value=0)
            saved = st.form_submit_button("Сохранить запись", type="primary", disabled=demo)
        if saved:
            hours, error = check_sleep(day, bed, wake)
            if error:
                st.error(error)
            else:
                payload = {
                    "user_id": user.id,
                    "sleep_date": day.isoformat(),
                    "bedtime": bed.isoformat(),
                    "wake_time": wake.isoformat(),
                    "duration_hours": hours,
                    "sleep_quality": int(quality),
                    "awakenings": int(awakenings),
                }
                try:
                    existing = (
                        sb.table("sleep_logs").select("id")
                        .eq("user_id", user.id).eq("sleep_date", day.isoformat()).execute().data
                    )
                    if existing:
                        sb.table("sleep_logs").update(payload).eq("id", existing[0]["id"]).eq("user_id", user.id).execute()
                    else:
                        sb.table("sleep_logs").insert(payload).execute()
                    st.session_state["flash"] = "Запись сохранена. Повторный ввод за ту же дату обновляет запись."
                    st.rerun()
                except Exception:
                    st.error("Запись не сохранена. Проверьте подключение Supabase и политики RLS.")

    period = st.radio("Период", [7, 30], index=0, horizontal=True, format_func=lambda n: f"{n} дней")
    df = row_dataframe(rows)
    start_date = pd.Timestamp(local_today() - timedelta(days=period - 1))
    selected = df[df["sleep_date"] >= start_date]
    a, b, c = st.columns(3)
    a.metric("Средняя длительность", format_hours(selected.duration_hours.mean()) if not selected.empty else "—")
    b.metric("Записано ночей", f"{len(selected)} из {period}")
    c.metric("Среднее качество", f"{selected.sleep_quality.mean():.1f} / 5" if not selected.empty else "—")

    st.markdown("#### Продолжительность сна")
    if selected.empty:
        st.info("Пока нет записей за выбранный период.")
    else:
        days = [(local_today() - timedelta(days=i)).isoformat() for i in range(period - 1, -1, -1)]
        chart = (
            selected.assign(label=selected.sleep_date.dt.strftime("%Y-%m-%d"))
            .set_index("label")[["duration_hours"]]
            .reindex(days)
            .rename(columns={"duration_hours": "Часы сна"})
        )
        st.bar_chart(chart, height=250)
        st.caption("Пустые дни — отсутствующие записи. Длительность не учитывает время бодрствования между пробуждениями.")

    st.markdown("#### История")
    if df.empty:
        st.caption("История появится после первой записи.")
    else:
        shown = df.sort_values("sleep_date", ascending=False).copy()
        shown["sleep_date"] = shown["sleep_date"].dt.strftime("%d.%m.%Y")
        shown["duration_hours"] = shown["duration_hours"].map(format_hours)
        st.dataframe(shown[[
            "sleep_date", "bedtime", "wake_time", "duration_hours", "sleep_quality", "awakenings"
        ]].rename(columns={
            "sleep_date": "Дата", "bedtime": "Засыпание",
            "wake_time": "Пробуждение", "duration_hours": "Длительность",
            "sleep_quality": "Качество", "awakenings": "Пробуждения",
        }), hide_index=True, use_container_width=True)
        if not demo:
            export = df.copy()
            export["sleep_date"] = export["sleep_date"].dt.strftime("%Y-%m-%d")
            st.download_button(
                "⬇ Скачать историю (CSV)",
                data=export.to_csv(index=False).encode("utf-8-sig"),
                file_name="balanceai_sleep.csv",
                mime="text/csv",
            )
            with st.expander("Редактировать или удалить запись"):
                options = df.sort_values("sleep_date", ascending=False)
                chosen_date = st.selectbox(
                    "Выберите ночь", options["sleep_date"].dt.strftime("%Y-%m-%d").tolist()
                )
                record = options[options["sleep_date"].dt.strftime("%Y-%m-%d") == chosen_date].iloc[0]
                # Подтверждение снаружи формы: внутри формы checkbox не обновляет
                # disabled-кнопку до отправки, поэтому удаление было недоступным.
                confirm_delete = st.checkbox(
                    "Подтверждаю удаление выбранной записи",
                    key=f"confirm_delete_{chosen_date}",
                )
                with st.form(f"edit_{chosen_date}"):
                    ebed = st.time_input("Засыпание", time.fromisoformat(str(record.bedtime)))
                    ewake = st.time_input("Пробуждение", time.fromisoformat(str(record.wake_time)))
                    eq = st.slider("Качество", 1, 5, int(record.sleep_quality))
                    ea = st.number_input("Пробуждения", 0, 30, int(record.awakenings))
                    update = st.form_submit_button("Сохранить изменения", type="primary")
                    delete = st.form_submit_button("Удалить запись", disabled=not confirm_delete)
                if update:
                    hours, error = check_sleep(datetime.fromisoformat(chosen_date).date(), ebed, ewake)
                    if error:
                        st.error(error)
                    else:
                        try:
                            sb.table("sleep_logs").update({
                                "bedtime": ebed.isoformat(), "wake_time": ewake.isoformat(),
                                "duration_hours": hours, "sleep_quality": int(eq),
                                "awakenings": int(ea),
                            }).eq("id", int(record.id)).eq("user_id", user.id).execute()
                            st.session_state.flash = "Запись изменена."
                            st.rerun()
                        except Exception:
                            st.error("Не удалось изменить запись.")
                if delete and confirm_delete:
                    try:
                        sb.table("sleep_logs").delete().eq("id", int(record.id)).eq("user_id", user.id).execute()
                        st.session_state.flash = "Запись удалена."
                        st.rerun()
                    except Exception:
                        st.error("Не удалось удалить запись.")


def personalized_guidance(prediction, values):
    """Actionable educational suggestions, grounded in actual inputs.
    
    Random Forest predicts the demonstration zone. Advice is generated by
    transparent rules, not by an external LLM or a medical diagnostic system.
    """
    deadlines = int(values["deadlines"])
    tasks = int(values["study_tasks"])
    sleep_hours = float(values["sleep_hours"])
    quality = int(values["sleep_quality"])
    night_activity = int(values["night_activity"])

    observations = [
        f"Ближайшие дедлайны: {deadlines} (условный показатель модели).",
        f"Невыполненные учебные задачи: {tasks} (диапазон модели — от 1 до 11).",
        f"Сон: {format_hours(sleep_hours)}; самооценка качества — {quality} из 5.",
        f"Ночная активность: {night_activity} из 5 по условной шкале модели.",
    ]

    steps = []
    if deadlines >= 4:
        steps.append(
            "Откройте список заданий в учебном портале, выпишите ближайшие сроки "
            "и выберите одно самое срочное задание на сегодня."
        )
    elif deadlines >= 1:
        steps.append(
            "Проверьте ближайшие дедлайны, выделите время на одно важное "
            "задание и заложите небольшой резерв перед сдачей."
        )
    else:
        steps.append(
            "Сохраняйте учебный план: проверьте предстоящие задания и "
            "оставьте свободное время для отдыха."
        )

    if tasks >= 8:
        steps.append(
            "Разделите большие задачи на небольшие этапы, начните с "
            "посильного шага и обсудите перенос сроков с преподавателем, "
            "если нагрузка становится непосильной."
        )
    elif tasks >= 4:
        steps.append(
            "Составьте реалистичный план: чередуйте сосредоточенную работу "
            "с короткими перерывами."
        )
    else:
        steps.append(
            "Не заполняйте всё свободное время новыми делами — "
            "оставьте место для восстановления."
        )

    if sleep_hours < 6:
        steps.append(
            "Сегодня постарайтесь выделить больше времени на сон. "
            "Если недостаток сна повторяется, обсудите это с медицинским специалистом."
        )
    elif sleep_hours < 7:
        steps.append(
            "По возможности сделайте вечер спокойнее и попробуйте "
            "постепенно увеличить время сна."
        )
    else:
        steps.append(
            "Поддерживайте регулярный график сна и ориентируйтесь "
            "также на собственное самочувствие."
        )

    if quality <= 2 or night_activity >= 4:
        steps.append(
            "Отметьте, что мешало отдыху. Если плохое качество сна "
            "или ночные пробуждения продолжаются, обратитесь за консультацией."
        )

    messages = {
        "Жёлтая": (
            "По введённым данным модель показывает сравнительно невысокую "
            "условную нагрузку. Поддерживайте привычный режим и не забывайте про отдых."
        ),
        "Оранжевая": (
            "Нагрузка может нарастать. Расставьте приоритеты и следите, "
            "хватает ли времени на восстановление."
        ),
        "Красная": (
            "Модель показывает высокую условную нагрузку. Не пытайтесь "
            "закрыть все задачи одновременно: сократите необязательные дела, "
            "обсудите дедлайны и попросите поддержки, если становится тяжело."
        ),
        "Чёрная": (
            "Модель показывает очень высокую условную нагрузку. "
            "Сейчас полезно снизить интенсивность работы, выделить время "
            "на отдых и обсудить ситуацию с человеком, которому вы доверяете."
        ),
    }
    return messages.get(prediction, "Обратите внимание на баланс учёбы и отдыха."), observations, steps


def render_guidance(prediction, values):
    headline, observations, steps = personalized_guidance(prediction, values)
    st.markdown("### 🧠 Персональный совет BalanceAI")
    if prediction == "Чёрная":
        st.error(headline)
    elif prediction == "Красная":
        st.warning(headline)
    elif prediction == "Оранжевая":
        st.info(headline)
    else:
        st.success(headline)

    with st.expander("🔎 Какие показатели учтены в анализе?", expanded=True):
        for observation in observations:
            st.write(f"• {observation}")
        st.caption(
            "Перечень показывает введённые признаки, а не доказательство "
            "того, какой из них стал причиной решения Random Forest."
        )

    st.markdown("#### ✅ Практический план на сегодня")
    for number, step in enumerate(steps[:4], start=1):
        st.write(f"**{number}.** {step}")

    if prediction in ("Красная", "Чёрная"):
        st.markdown("#### 🤝 Поддержка психолога")
        st.write(
            "Высокая зона не означает диагноз «выгорание». Но если вы "
            "длительно чувствуете истощение, тревогу, потерю сил или "
            "учёба мешает обычной жизни, стоит обратиться к психологу "
            "университета, психологу-консультанту либо другому специалисту."
        )
        st.markdown("**Психолог университета — демонстрационный контакт**")
        st.code("+7 (000) 000-00-00", language=None)
        st.caption(
            "⚠️ Номер вымышленный, не существует как подтверждённый контакт "
            "и не предназначен для звонков. Узнайте реальный номер "
            "психолога в своём учебном заведении."
        )
        if prediction == "Чёрная":
            st.info(
                "Если вам кажется, что вы не можете справиться в одиночку, "
                "свяжитесь с близким человеком или специалистом уже сегодня. "
                "При непосредственной угрозе безопасности обращайтесь "
                "за экстренной помощью."
            )
    elif prediction == "Оранжевая":
        st.caption(
            "Если состояние ухудшается или напряжение не проходит, "
            "можно заранее обратиться за поддержкой к психологу университета."
        )

    with st.expander("ℹ️ Как ИИ сформировал этот совет"):
        st.write(
            "Random Forest — алгоритм машинного обучения, который по пяти "
            "показателям присваивает одну из четырёх демонстрационных зон. "
            "Текстовые рекомендации далее формируются по заранее заданным "
            "правилам с учётом ваших чисел. Мы не используем генеративную "
            "языковую модель или медицинскую диагностику."
        )
        st.caption(
            "Обучение проводилось на синтетических данных; результат "
            "не оценивает клинический риск выгорания."
        )


def render_analysis(rows):
    st.subheader("📚 Анализ ИИ")
    st.caption("Random Forest классифицирует комбинацию пяти показателей в одну из четырёх условных зон.")
    df = row_dataframe(rows)
    latest = df.sort_values("sleep_date", ascending=False).iloc[0] if not df.empty else None

    if latest is not None:
        source = st.radio(
            "Данные сна",
            ["Из трекера сна", "Ввести вручную"],
            horizontal=True,
        )
    else:
        source = "Ввести вручную"
        st.info("Записей сна пока нет — заполните показатели вручную.")

    # Автоматическое чтение того же состояния, что видит учебный симулятор.
    # Не требуется вручную выбирать источник или переносить данные.
    stats = portal_stats()
    with st.form("analyze"):
        st.markdown("#### Учёба · автоматически из портала (демо)")
        a, b = st.columns(2)
        deadlines = stats["deadlines"]
        study_tasks = stats["study_tasks"]
        a.metric("Дедлайны на 7 дней", stats["actual_due"])
        b.metric("Активных заданий", stats["actual_tasks"])
        st.caption(
            "🔗 Данные подставлены из учебного симулятора автоматически. "
            "Модель поддерживает до 7 дедлайнов и 11 задач; "
            "при отсутствии задач технически подставляется 1. "
            "Настоящий IEC/iPortal не подключён."
        )

        st.markdown("#### Восстановление")
        c, d = st.columns(2)
        if latest is not None and source == "Из трекера сна":
            sleep_hours = min(9.0, max(3.0, float(latest.duration_hours)))
            sleep_quality = int(latest.sleep_quality)
            st.caption(
                f"Использована последняя запись за {latest.sleep_date.strftime('%d.%m.%Y')}: "
                f"{format_hours(latest.duration_hours)}. Для модели время ограничено диапазоном 3–9 ч."
            )
            c.metric("Продолжительность сна", f"{sleep_hours:.1f} ч")
            d.metric("Качество сна", f"{sleep_quality} / 5")
        else:
            sleep_hours = c.slider("Сон, часы", 3.0, 9.0, 7.0, 0.5)
            sleep_quality = d.slider("Качество сна", 1, 5, 3)

        night_activity = st.slider(
            "Ночная активность (условная шкала модели)", 0, 5, 1,
            help="Отдельный условный показатель модели; число пробуждений не подставляется автоматически."
        )
        submitted = st.form_submit_button(
            "✨ Проанализировать состояние", type="primary", use_container_width=True
        )
    if not submitted:
        st.info("Заполните показатели и нажмите «Проанализировать состояние».")
        return

    values = {
        "deadlines": deadlines, "study_tasks": study_tasks,
        "sleep_hours": sleep_hours, "sleep_quality": sleep_quality,
        "night_activity": night_activity,
    }
    try:
        model = load_model()
        sample = pd.DataFrame([values], columns=FEATURES)
        prediction = str(model.predict(sample)[0])
        probabilities = model.predict_proba(sample)[0] if hasattr(model, "predict_proba") else None
    except Exception as exc:
        # Техническая ошибка видна администратору в Streamlit Logs, но не пользователям.
        import traceback
        print("[BalanceAI] AI model prediction failure:", type(exc).__name__, flush=True)
        traceback.print_exc()
        st.error(
            "Анализ ИИ временно недоступен. "
            "Администратор может найти подробности в Streamlit → Manage app → Logs."
        )
        return

    icon, label, advice = ZONES.get(
        prediction, ("ℹ️", "Результат классификации", "Сохраняйте баланс нагрузки и отдыха.")
    )
    st.divider()
    st.markdown("### Результат")
    l, r = st.columns([1, 2])
    l.metric("Определённая зона", f"{icon} {prediction}")
    l.caption(label)
    r.info(advice)
    render_guidance(prediction, values)
    if probabilities is not None:
        chart = pd.DataFrame({
            "Зона": list(model.classes_),
            "Оценка модели": probabilities,
        }).set_index("Зона")
        st.markdown("#### Оценки модели по классам")
        st.bar_chart(chart, height=230)
        st.caption("Это внутренние оценки классификатора, а не клиническая вероятность выгорания.")
    st.warning("Модель обучена на синтетических данных. Прогноз не является диагнозом или научно подтверждённым риском выгорания.")



# Независимая учебная симуляция: без входа или подключения к IEC/iPortal.
# Единый список задач в st.session_state связывает "портал" и анализ ИИ.
def default_portal_tasks():
    today = local_today()
    sample = [
        ("Архитектурное проектирование", "Эскиз павильона", 1),
        ("Начертательная геометрия", "Практическая работа", 2),
        ("История архитектуры", "Подготовка к тесту", 3),
        ("Английский язык", "Работа с текстом", 5),
        ("Информационные технологии", "Презентация", 8),
    ]
    return [
        {"id": i + 1, "course": subject, "title": title,
         "deadline": (today + timedelta(days=offset)).isoformat(), "done": False}
        for i, (subject, title, offset) in enumerate(sample)
    ]


def portal_tasks():
    if "mock_portal_tasks" not in st.session_state:
        st.session_state.mock_portal_tasks = default_portal_tasks()
    return st.session_state.mock_portal_tasks


def portal_stats():
    """Вызывается и из портала, и из раздела анализа: нет ручной синхронизации."""
    active = [task for task in portal_tasks() if not task["done"]]
    due = sum(
        0 <= (datetime.fromisoformat(task["deadline"]).date() - local_today()).days <= 7
        for task in active
    )
    # Модель обучена на 0–7 дедлайнах и 1–11 заданиях.
    return {"deadlines": min(7, due), "study_tasks": min(11, max(1, len(active))),
            "actual_due": due, "actual_tasks": len(active)}


def render_portal():
    st.subheader("🎓 Учебный портал — демонстрация")
    st.warning(
        "Неофициальная симуляция: нет подключения к IEC/iPortal. "
        "Все предметы, задания и сроки являются примерами, а не университетскими данными."
    )
    st.caption(
        "Изменения в заданиях немедленно отражаются в BalanceAI, "
        "но хранятся только до завершения сессии браузера."
    )
    tasks = portal_tasks()
    stats = portal_stats()
    a, b, c = st.columns(3)
    a.metric("Невыполненные задания", stats["actual_tasks"])
    b.metric("Дедлайны на 7 дней", stats["actual_due"])
    c.metric("Выполненные задания", sum(task["done"] for task in tasks))

    st.markdown("#### Задания и сроки")
    for task in sorted(tasks, key=lambda obj: obj["deadline"]):
        tleft, tright = st.columns([5, 1])
        tleft.markdown(f"**{task['title']}**")
        day = datetime.fromisoformat(task["deadline"]).date()
        days_left = (day - local_today()).days
        when = "сегодня" if days_left == 0 else (
            f"через {days_left} дн." if days_left > 0 else "просрочено"
        )
        tleft.caption(f"{task['course']} · {day.strftime('%d.%m.%Y')} · {when}")
        status = tright.checkbox("Готово", value=task["done"], key=f"mock_portal_{task['id']}")
        task["done"] = status

    st.divider()
    with st.expander("➕ Добавить задание в симуляцию"):
        with st.form("portal_add_task", clear_on_submit=True):
            course = st.text_input("Предмет", placeholder="Например, Архитектурное проектирование")
            title = st.text_input("Название задания", placeholder="Например, Сдать план")
            deadline = st.date_input("Дедлайн", value=local_today() + timedelta(days=2))
            add = st.form_submit_button("Добавить", type="primary")
        if add:
            if not course.strip() or not title.strip():
                st.error("Заполните название предмета и задания.")
            else:
                tasks.append({
                    "id": max((t["id"] for t in tasks), default=0) + 1,
                    "course": course.strip()[:100], "title": title.strip()[:150],
                    "deadline": deadline.isoformat(), "done": False,
                })
                st.rerun()
    if st.button("↺ Сбросить демонстрационные задания"):
        st.session_state.mock_portal_tasks = default_portal_tasks()
        for key in list(st.session_state.keys()):
            if key.startswith("mock_portal_"):
                del st.session_state[key]
        st.rerun()
    st.info(
        "🔗 Автоматическая связь: дедлайны и количество оставшихся заданий "
        "уже доступны в «Анализ ИИ». При переходе туда ничего переносить не нужно."
    )


def render_about():
    st.subheader("ℹ️ О BalanceAI")
    st.write(
        "BalanceAI — независимый учебный прототип с дневником сна, "
        "неофициальной симуляцией учебного портала и ИИ-анализом нагрузки. "
        "Проект не связан с IEC/iPortal."
    )
    st.markdown("#### Как это работает")
    st.write(
        "Пользователь записывает время сна и качество отдыха вручную. "
        "Модель Random Forest анализирует пять признаков: число дедлайнов, учебные "
        "задачи, продолжительность и качество сна, условную ночную активность. "
        "Результат — одна из четырёх демонстрационных зон."
    )
    st.markdown("#### Советы и помощь")
    st.write(
        "После классификации BalanceAI предлагает рекомендации на основе введённых "
        "показателей. Советы формируются правилами, а не генеративной моделью; "
        "высокая зона не является диагнозом выгорания. Контакт психолога в демоверсии вымышленный."
    )
    st.markdown("#### Технологии")
    st.write("Python · Streamlit · scikit-learn · pandas · Supabase Auth · PostgreSQL")
    st.markdown("#### Ограничения и конфиденциальность")
    st.info(
        "Это прототип на синтетических данных. Приложение не определяет фазы сна, "
        "не измеряет сон автоматически и не ставит медицинских диагнозов. "
        "В режиме демо используются исключительно вымышленные записи. "
        "Доступ к реальным записям должен быть ограничен Row Level Security в Supabase."
    )
    st.markdown("#### Сценарий демонстрации")
    st.write(
        "1. Откройте деморежим. 2. В «Учебном портале (демо)» отметьте "
        "задание выполненным или добавьте новое. 3. На главной странице "
        "покажите автоматически обновлённые дедлайны. 4. В «Анализ ИИ» "
        "покажите те же числа и выполните прогноз. "
        "5. Объясните, что данные портала вымышленные."
    )


st.markdown(
    """
<style>
/* BalanceAI • Midnight Violet, custom student project design. */
:root { color-scheme:dark; --ba-violet:#a78bfa; --ba-bg:#12111c; --ba-card:#211f2f; }
[data-testid="stAppViewContainer"]{
  background:radial-gradient(ellipse 60% 360px at 85% 0%,rgba(112,65,218,.22),transparent),
             radial-gradient(ellipse 48% 350px at 5% 15%,rgba(139,92,246,.14),transparent),
             #12111c;
  color:#f5f1ff;
}
[data-testid="stHeader"] {background:rgba(18,17,28,.88);}
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4 {color:#f5f1ff;}
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] label {color:#ede7fb;}
[data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p {color:#aaa4bd;}
.main .block-container {max-width:1120px;padding-top:1.3rem;padding-bottom:3.3rem;}
h1,h2,h3 {letter-spacing:-.035em;}
.hero {
  isolation:isolate;position:relative;overflow:hidden;
  border-radius:25px;padding:35px 40px;margin:8px 0 25px;
  background:linear-gradient(110deg,#231b38 0%,#222035 50%,#2e214e 100%);
  border:1px solid rgba(194,171,253,.2);
  box-shadow:0 16px 50px rgba(0,0,0,.28),inset 0 1px 0 rgba(255,255,255,.06);
}
.hero:before{
  content:"";position:absolute;z-index:-1;width:300px;height:300px;
  right:-50px;top:-140px;border-radius:50%;
  background:radial-gradient(circle,rgba(157,92,255,.55),rgba(124,58,237,.14) 45%,transparent 70%);
  filter:blur(15px);
}
.hero:after{
  content:"";position:absolute;z-index:-1;width:200px;height:180px;
  right:180px;bottom:-130px;border-radius:50%;
  background:rgba(144,103,255,.22);filter:blur(50px);
}
.hero .hero-eyebrow {display:inline-flex;font-size:.73rem;font-weight:750;letter-spacing:.14em;
  text-transform:uppercase;color:#d5c4ff;margin-bottom:16px;}
.hero h1{font-size:2.65rem;line-height:1.13;color:#fff!important;margin:0;font-weight:800;}
.hero p{color:#ded4f3!important;margin:14px 0 0;font-size:1.05rem;}
.hero .hero-line{height:1px;background:rgba(255,255,255,.15);margin:24px 0 14px;}
.hero .hero-meta{color:#b9acd5;font-size:.85rem;}
div[data-testid="stMetric"]{
  border:1px solid rgba(186,160,255,.17);border-radius:20px;
  padding:1.15rem 1.15rem;background:linear-gradient(145deg,#272336,#1e1c2b);
  min-height:124px;box-shadow:0 6px 22px rgba(0,0,0,.13);
}
[data-testid="stMetricLabel"]{color:#b5a9cf;}
[data-testid="stMetricValue"]{color:#d4bdff;letter-spacing:-.03em;font-weight:700;}
div[data-testid="stForm"]{
  background:rgba(37,33,53,.75);border:1px solid rgba(184,158,255,.19);
  border-radius:20px;padding:22px;
}
[data-testid="stVerticalBlockBorderWrapper"] > div {border-radius:18px;}
div.stButton > button,div.stFormSubmitButton > button,div.stDownloadButton > button{
  border-radius:12px;font-weight:650;min-height:42px;transition:all .14s ease;
}
div.stButton > button[kind="primary"],div.stFormSubmitButton > button[kind="primary"]{
  background:linear-gradient(95deg,#7150db,#9469f1);border:1px solid #926cf2;color:#fff;
  box-shadow:0 5px 18px rgba(123,81,223,.21);
}
div.stButton > button[kind="primary"]:hover,div.stFormSubmitButton > button[kind="primary"]:hover{
  color:#fff;background:#a17afe;border-color:#bba0ff;
}
[data-testid="stRadio"] div[role="radiogroup"]{gap:8px;flex-wrap:wrap;}
[data-testid="stRadio"] div[role="radiogroup"] label{
  border:1px solid rgba(192,173,239,.17);background:#272238;
  padding:10px 14px;border-radius:13px;white-space:normal;
}
[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked){
  background:rgba(120,83,222,.27);border-color:rgba(189,156,255,.66);
}
[data-testid="stRadio"] div[role="radiogroup"] label p {color:#eee7ff;}
[data-testid="stAppViewContainer"] input,
[data-testid="stAppViewContainer"] textarea{
  color:#f7f2ff!important;-webkit-text-fill-color:#f7f2ff;
}
[data-testid="stAppViewContainer"] input::placeholder,
[data-testid="stAppViewContainer"] textarea::placeholder{
  color:#a39ab6;-webkit-text-fill-color:#a39ab6;
}
[data-testid="stAlert"]{border-radius:15px;}
[data-testid="stExpander"]{border-radius:15px;overflow:hidden;}
[data-testid="stDataFrame"]{border-radius:15px;overflow:hidden;}
.section-kicker{font-size:.73rem;letter-spacing:.14em;font-weight:750;text-transform:uppercase;
  color:#bda5f8;margin:18px 0 4px;}
.caption-banner{border-radius:14px;background:#302748;padding:14px 17px;color:#e6d9ff;font-size:.9rem;}
@media(max-width:700px){
  .main .block-container{padding:1rem .75rem 2rem;}
  .hero{padding:27px 22px;border-radius:20px;margin-bottom:18px;}
  .hero h1{font-size:2.1rem;}
  .hero p{font-size:.94rem;}
  div[data-testid="stMetric"]{padding:.84rem;min-height:105px;}
  [data-testid="stMetricValue"]{font-size:1.28rem;}
  div[data-testid="stForm"]{padding:15px;}
  [data-testid="stRadio"] div[role="radiogroup"] label{padding:8px 9px;}
}
</style>
<div class="hero">
  <div class="hero-eyebrow">BALANCEAI / STUDENT WELLBEING</div>
  <h1>🌿 BalanceAI</h1>
  <p>Умный баланс между учёбой и отдыхом</p>
  <div class="hero-line"></div>
  <div class="hero-meta">Учебные дедлайны · Сон · Персональные рекомендации</div>
</div>
    """,
    unsafe_allow_html=True,
)

sb = get_client()
demo = st.session_state.get("demo_mode", False)
user = None

if not demo and st.session_state.get("recovering"):
    if sb is not None:
        render_recovery(sb)
    else:
        st.error("Не удалось подключиться к базе данных.")
    st.stop()

if not demo and not st.session_state.get("logged_in"):
    st.caption("Персональный дневник сна · прогноз учебной нагрузки · недельные отчёты")
    if sb is None:
        st.warning("Авторизация временно недоступна: не настроены Secrets Supabase.")
    else:
        render_auth(sb)
    st.divider()
    if st.button("🎓 Открыть демоверсию без регистрации", use_container_width=True):
        st.session_state.demo_mode = True
        st.rerun()
    st.caption("В демоверсии используются только вымышленные записи; ничего не записывается в базу.")
    st.stop()

if not demo:
    try:
        user_response = sb.auth.get_user()
        user = user_response.user
        if user is None:
            raise RuntimeError("Session expired")
    except Exception:
        st.session_state.pop("logged_in", None)
        st.session_state.pop("sb_client", None)
        st.session_state["auth_notice"] = "Сессия закончилась. Войдите ещё раз."
        st.rerun()

with st.sidebar:
    if demo:
        st.success("🎓 Демонстрационный режим")
        st.caption("Нет доступа к чужим личным данным")
        if st.button("Вернуться к входу"):
            st.session_state.demo_mode = False
            st.rerun()
    else:
        st.success("🔒 Личный кабинет")
        st.caption(user.email)
        if st.button("Выйти из аккаунта"):
            try:
                sb.auth.sign_out()
            except Exception:
                pass
            st.session_state.clear()
            st.rerun()

if st.session_state.get("flash"):
    st.success(st.session_state.pop("flash"))
if st.session_state.get("auth_notice"):
    st.info(st.session_state.pop("auth_notice"))
if demo:
    rows = demo_rows()
else:
    try:
        rows = fetch_sleep(sb, user.id, days=30)
    except Exception:
        rows = []
        st.error("Не удалось загрузить записи из Supabase. Проверьте таблицу sleep_logs и политики RLS.")

if demo:
    st.caption("🎓 ДЕМО: данные вымышленные, сохранение отключено.")
else:
    st.caption(f"🔒 Вы вошли как {user.email}. Ваши данные видны только вам при включённых политиках RLS.")

page = st.radio(
    "Навигация",
    ["🏠 Главная", "🎓 Учебный портал (демо)", "🌙 Трекер сна", "📚 Анализ ИИ", "ℹ️ О проекте"],
    horizontal=True,
    label_visibility="collapsed",
)

if page == "🏠 Главная":
    render_home(rows, demo)
elif page == "🎓 Учебный портал (демо)":
    render_portal()
elif page == "🌙 Трекер сна":
    render_sleep(sb, user, rows, demo)
elif page == "📚 Анализ ИИ":
    render_analysis(rows)
else:
    render_about()

st.divider()
st.caption("BalanceAI · учебный проект · синтетические данные ИИ · не медицинская диагностика")
